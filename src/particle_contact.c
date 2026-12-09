// SPDX-FileCopyrightText: 2026 Erin Catto
// SPDX-License-Identifier: MIT

#include "aabb.h"
#include "body.h"
#include "core.h"
#include "particle_simd.h"
#include "particle_system.h"
#include "physics_world.h"
#include "platform.h"
#include "shape.h"
#include "solver_set.h"

#include "box2d/math_functions.h"

#include <float.h>
#include <math.h>
#include <string.h>

// Particle contacts, see docs/particles_design.md section 6.
//
// Particles are sorted by key = major << minorBits | (minor + 1). For a particle a, the candidates
// for contacts (a, b) with a < b are two contiguous runs of the sorted arrays:
// 1. the rest of the cell of a and the next cell in the same row: keys in (key, key + 1]
// 2. the cells minor - 1 .. minor + 1 of the next row: keys in [key + rowStep - 1, key + rowStep + 1]
// Both runs are found with cursors that only move forward. A single kernel tests a against a run.

// Test particle a against the particles [runStart, runEnd). This is the scalar reference kernel. A
// wide kernel must produce identical contacts in identical order.
int b2ParticleContactRun( const b2Vec2* positions, const uint32_t* flags, int a, int runStart, int runEnd,
						  float diameter, b2ParticleContact* out )
{
	float squaredDiameter = diameter * diameter;
	float inverseDiameter = 1.0f / diameter;
	b2Vec2 pa = positions[a];
	uint32_t flagsA = flags[a];

	int count = 0;
	for ( int b = runStart; b < runEnd; ++b )
	{
		b2Vec2 d = b2Sub( positions[b], pa );
		float distanceSquared = d.x * d.x + d.y * d.y;
		if ( distanceSquared < squaredDiameter )
		{
			b2ParticleContact* contact = out + count;
			contact->indexA = a;
			contact->indexB = b;
			contact->flags = flagsA | flags[b];

			if ( distanceSquared > 0.0f )
			{
				// 1 - distance / diameter
				float invDistance = 1.0f / sqrtf( distanceSquared );
				contact->weight = 1.0f - distanceSquared * invDistance * inverseDiameter;
				contact->normal = (b2Vec2){ invDistance * d.x, invDistance * d.y };
			}
			else
			{
				// Coincident particles
				contact->weight = 1.0f;
				contact->normal = b2Vec2_zero;
			}

			count += 1;
		}
	}

	return count;
}

// Wide kernel: the same contacts in the same order with the same arithmetic as b2ParticleContactRun,
// four candidates at a time. Loads stay within [0, runEnd): the last chunk of a run is shifted down to
// end at runEnd and the lanes before the run are masked off.
static int b2ParticleContactRunWide( const b2Vec2* positions, const uint32_t* flags, int a, int runStart, int runEnd,
									 float diameter, b2ParticleContact* out )
{
	if ( runEnd < 4 )
	{
		return b2ParticleContactRun( positions, flags, a, runStart, runEnd, diameter, out );
	}

	float squaredDiameter = diameter * diameter;
	float inverseDiameter = 1.0f / diameter;
	b2Vec2 pa = positions[a];
	uint32_t flagsA = flags[a];

	b2ParticleFloat4 ax = b2ParticleSplat( pa.x );
	b2ParticleFloat4 ay = b2ParticleSplat( pa.y );
	b2ParticleFloat4 maxSquared = b2ParticleSplat( squaredDiameter );
	b2ParticleFloat4 invDiameter = b2ParticleSplat( inverseDiameter );
	b2ParticleFloat4 zero = b2ParticleSplat( 0.0f );
	b2ParticleFloat4 one = b2ParticleSplat( 1.0f );

	int count = 0;
	for ( int b = runStart; b < runEnd; b += 4 )
	{
		int base = b;
		uint32_t valid = 0xF;
		int remaining = runEnd - b;
		if ( remaining < 4 )
		{
			base = runEnd - 4;
			valid = ( 0xFu << ( 4 - remaining ) ) & 0xFu;
		}

		b2ParticleFloat4 x, y;
		b2ParticleLoadVec2x4( positions + base, &x, &y );
		b2ParticleFloat4 dx = b2ParticleSub( x, ax );
		b2ParticleFloat4 dy = b2ParticleSub( y, ay );
		b2ParticleFloat4 distanceSquared = b2ParticleAdd( b2ParticleMul( dx, dx ), b2ParticleMul( dy, dy ) );

		uint32_t hits = b2ParticleLessMask( distanceSquared, maxSquared ) & valid;
		if ( hits == 0 )
		{
			continue;
		}

		// Coincident particles get weight 1 and a zero normal. Their lanes compute inf and NaN here.
		b2ParticleFloat4 invDistance = b2ParticleDiv( one, b2ParticleSqrt( distanceSquared ) );
		b2ParticleFloat4 weight = b2ParticleSub( one, b2ParticleMul( b2ParticleMul( distanceSquared, invDistance ), invDiameter ) );
		weight = b2ParticleSelectPositive( distanceSquared, weight, one );
		b2ParticleFloat4 nx = b2ParticleSelectPositive( distanceSquared, b2ParticleMul( invDistance, dx ), zero );
		b2ParticleFloat4 ny = b2ParticleSelectPositive( distanceSquared, b2ParticleMul( invDistance, dy ), zero );

		// Branch free: writes all four lanes and advances over the hits
		count = b2ParticleEmitContacts4( out, count, a, base, flags, flagsA, weight, nx, ny, hits );
	}

	return count;
}

void b2FindParticleContactsStage( b2ParticleSystem* system, b2ParticleStepContext* context, int stripStart,
								  int stripEnd, int workerIndex )
{
	B2_UNUSED( context, workerIndex );

	const uint32_t* keys = system->keys;
	const b2Vec2* positions = system->buffers.positions;
	const uint32_t* flags = system->buffers.flags;
	int count = system->count;
	int minorBits = system->minorBits;
	uint32_t maxMajor = system->maxMajor;
	uint32_t rowStep = 1u << minorBits;
	float diameter = system->diameter;

	for ( int stripIndex = stripStart; stripIndex < stripEnd; ++stripIndex )
	{
		const b2ParticleStrip* strip = system->strips.data + stripIndex;
		b2ParticleStripOutput* output = system->stripOutputs.data + stripIndex;
		b2Array_Clear( output->contacts );

		int cellEnd = strip->start;
		int nextRowStart = strip->start;
		int nextRowEnd = strip->start;

		// Particles of one cell share the end of run 1 and all of run 2, so the cursors advance per cell
		int a = strip->start;
		while ( a < strip->end )
		{
			uint32_t key = keys[a];
			int cellStop = a + 1;
			while ( cellStop < count && keys[cellStop] == key )
			{
				cellStop += 1;
			}

			// Run 1: rest of this cell and the next cell in this row. The minor offset leaves room so
			// key + 1 never carries into the major bits.
			if ( cellEnd < cellStop )
			{
				cellEnd = cellStop;
			}

			uint32_t cellLimit = key + 1;
			while ( cellEnd < count && keys[cellEnd] <= cellLimit )
			{
				cellEnd += 1;
			}

			// Run 2: cells minor - 1 .. minor + 1 of the next row
			int runStart = 0;
			int runEnd = 0;
			if ( ( key >> minorBits ) < maxMajor )
			{
				uint32_t lowerKey = key + rowStep - 1;
				uint32_t upperKey = key + rowStep + 1;

				while ( nextRowStart < count && keys[nextRowStart] < lowerKey )
				{
					nextRowStart += 1;
				}

				if ( nextRowEnd < nextRowStart )
				{
					nextRowEnd = nextRowStart;
				}

				while ( nextRowEnd < count && keys[nextRowEnd] <= upperKey )
				{
					nextRowEnd += 1;
				}

				runStart = nextRowStart;
				runEnd = nextRowEnd;
			}

			// Room for every candidate of the cell plus the four lanes the wide kernel may write past a run
			int contactCount = output->contacts.count;
			int cellCount = cellStop - a;
			b2Array_Grow( output->contacts, contactCount + cellCount * ( cellEnd - a + runEnd - runStart ) + 4 );
			b2ParticleContact* contacts = output->contacts.data;

			for ( ; a < cellStop; ++a )
			{
				contactCount += b2ParticleContactRunWide( positions, flags, a, a + 1, cellEnd, diameter, contacts + contactCount );
				contactCount += b2ParticleContactRunWide( positions, flags, a, runStart, runEnd, diameter, contacts + contactCount );
			}

			output->contacts.count = contactCount;
		}
	}
}

// Distance and normal from a shape to a point, as LiquidFun ComputeDistance per shape. Rounded shapes
// subtract their radius. The normal points from the shape toward the point.
void b2ParticleShapeDistance( const b2Shape* shape, b2Transform xf, b2Vec2 p, float* distance, b2Vec2* normal )
{
	switch ( shape->type )
	{
		case b2_circleShape:
		{
			b2Vec2 center = b2TransformPoint( xf, shape->circle.center );
			b2Vec2 d = b2Sub( p, center );
			float d1 = b2Length( d );
			*distance = d1 - shape->circle.radius;
			*normal = d1 > 0.0f ? b2MulSV( 1.0f / d1, d ) : b2Vec2_zero;
		}
		break;

		case b2_capsuleShape:
		case b2_segmentShape:
		case b2_chainSegmentShape:
		{
			b2Vec2 vertex1, vertex2;
			float radius = 0.0f;
			if ( shape->type == b2_capsuleShape )
			{
				vertex1 = shape->capsule.center1;
				vertex2 = shape->capsule.center2;
				radius = shape->capsule.radius;
			}
			else if ( shape->type == b2_segmentShape )
			{
				vertex1 = shape->segment.point1;
				vertex2 = shape->segment.point2;
			}
			else
			{
				vertex1 = shape->chainSegment.segment.point1;
				vertex2 = shape->chainSegment.segment.point2;
			}

			// As LiquidFun b2EdgeShape::ComputeDistance
			b2Vec2 v1 = b2TransformPoint( xf, vertex1 );
			b2Vec2 v2 = b2TransformPoint( xf, vertex2 );

			b2Vec2 d = b2Sub( p, v1 );
			b2Vec2 s = b2Sub( v2, v1 );
			float ds = b2Dot( d, s );
			if ( ds > 0.0f )
			{
				float s2 = b2Dot( s, s );
				if ( ds > s2 )
				{
					d = b2Sub( p, v2 );
				}
				else
				{
					d = b2MulSub( d, ds / s2, s );
				}
			}

			float d1 = b2Length( d );
			*distance = d1 - radius;
			*normal = d1 > 0.0f ? b2MulSV( 1.0f / d1, d ) : b2Vec2_zero;
		}
		break;

		case b2_polygonShape:
		{
			// As LiquidFun b2PolygonShape::ComputeDistance
			const b2Polygon* polygon = &shape->polygon;
			b2Vec2 pLocal = b2InvRotateVector( xf.q, b2Sub( p, xf.p ) );
			float maxDistance = -FLT_MAX;
			b2Vec2 normalForMaxDistance = pLocal;

			for ( int i = 0; i < polygon->count; ++i )
			{
				float dot = b2Dot( polygon->normals[i], b2Sub( pLocal, polygon->vertices[i] ) );
				if ( dot > maxDistance )
				{
					maxDistance = dot;
					normalForMaxDistance = polygon->normals[i];
				}
			}

			if ( maxDistance > 0.0f )
			{
				b2Vec2 minDistance = normalForMaxDistance;
				float minDistance2 = maxDistance * maxDistance;
				for ( int i = 0; i < polygon->count; ++i )
				{
					b2Vec2 delta = b2Sub( pLocal, polygon->vertices[i] );
					float distance2 = b2LengthSquared( delta );
					if ( minDistance2 > distance2 )
					{
						minDistance = delta;
						minDistance2 = distance2;
					}
				}

				*distance = sqrtf( minDistance2 ) - polygon->radius;
				*normal = b2Normalize( b2RotateVector( xf.q, minDistance ) );
			}
			else
			{
				*distance = maxDistance - polygon->radius;
				*normal = b2RotateVector( xf.q, normalForMaxDistance );
			}
		}
		break;

		default:
			*distance = FLT_MAX;
			*normal = b2Vec2_zero;
			break;
	}
}

typedef struct b2ParticleQueryContext
{
	b2World* world;
	b2ParticleSystem* system;
	b2ParticleStripOutput* output;
} b2ParticleQueryContext;

// Collect a shape that may interact with the particles of a strip. Runs on a worker, read only.
static bool b2ParticleCandidateCallback( int proxyId, uint64_t userData, void* context )
{
	B2_UNUSED( proxyId );

	int shapeId = (int)userData;
	b2ParticleQueryContext* queryContext = context;
	b2World* world = queryContext->world;
	b2ParticleSystem* system = queryContext->system;

	b2Shape* shape = world->shapes.data + shapeId;

	// Sensors ignore particles for now
	if ( shape->sensorIndex != B2_NULL_INDEX )
	{
		return true;
	}

	if ( b2ShouldFiltersCollide( system->def.filter, shape->filter ) == false )
	{
		return true;
	}

	b2Body* body = world->bodies.data + shape->bodyId;
	b2SolverSet* set = world->solverSets.data + body->setIndex;
	b2BodySim* bodySim = set->bodySims.data + body->localIndex;
	b2Pos origin = system->origin;

	b2ParticleShapeCandidate* candidate = b2Array_Emplace( queryContext->output->candidates );
	candidate->shapeId = shapeId;
	candidate->bodyId = shape->bodyId;
	candidate->transform = b2ToRelativeTransform( bodySim->transform, origin );
	candidate->box.lowerBound = b2SubPos( (b2Pos){ shape->aabb.lowerBound.x, shape->aabb.lowerBound.y }, origin );
	candidate->box.upperBound = b2SubPos( (b2Pos){ shape->aabb.upperBound.x, shape->aabb.upperBound.y }, origin );
	candidate->center = b2SubPos( bodySim->center, origin );
	candidate->invMass = bodySim->invMass;
	candidate->invInertia = bodySim->invInertia;

	// The motion of the body during the step is predicted from its velocity before the particle phase
	// changed it (the velocity realised by the last rigid body solve). The impulses of particle stages
	// are transient: a light body pushed by the weight of the fluid is held back by its joints and
	// contacts in the rigid solve, so predicting with them lets particles pass through it.
	const b2ParticleStepContext* stepContext = &world->particleStepContext;
	int snapshotIndex =
		shape->bodyId < stepContext->bodySnapshotMap.count ? stepContext->bodySnapshotMap.data[shape->bodyId] : B2_NULL_INDEX;
	if ( snapshotIndex != B2_NULL_INDEX )
	{
		const b2ParticleBodySnapshot* snapshot = stepContext->bodySnapshots.data + snapshotIndex;
		candidate->linearVelocity = snapshot->linearVelocity;
		candidate->angularVelocity = snapshot->angularVelocity;
	}
	else if ( body->setIndex == b2_awakeSet )
	{
		b2BodyState* state = set->bodyStates.data + body->localIndex;
		candidate->linearVelocity = state->linearVelocity;
		candidate->angularVelocity = state->angularVelocity;
	}
	else
	{
		// Static, sleeping and disabled bodies have no velocity
		candidate->linearVelocity = b2Vec2_zero;
		candidate->angularVelocity = 0.0f;
	}

	return true;
}

// Query the broad-phase trees for shapes overlapping a box relative to the system origin. The trees
// are quiescent during the particle phase so concurrent queries are safe.
// movingMargin grows the box for the trees of kinematic and dynamic bodies.
void b2QueryParticleCandidates( b2World* world, b2ParticleSystem* system, b2ParticleStripOutput* output, b2AABB box,
								float movingMargin )
{
	b2Array_Clear( output->candidates );

	b2AABB worldBox = b2OffsetAABB( box, system->origin );
	b2AABB movingBox = worldBox;
	movingBox.lowerBound.x -= movingMargin;
	movingBox.lowerBound.y -= movingMargin;
	movingBox.upperBound.x += movingMargin;
	movingBox.upperBound.y += movingMargin;

	b2ParticleQueryContext queryContext = { world, system, output };
	uint64_t maskBits = system->def.filter.maskBits;
	for ( int i = 0; i < b2_bodyTypeCount; ++i )
	{
		b2AABB queryBox = i == b2_staticBody ? worldBox : movingBox;
		b2DynamicTree_OverlapAABB( world->broadPhase.trees + i, queryBox, maskBits, b2ParticleCandidateCallback,
								   &queryContext );
	}
}

// Bounds of a range of particles. Four independent accumulators shorten the dependency chain, min and
// max are exact so the result does not depend on the order.
static b2AABB b2ComputeParticleBounds( const b2Vec2* positions, int start, int end )
{
	b2Vec2 lower[4], upper[4];
	for ( int k = 0; k < 4; ++k )
	{
		lower[k] = positions[start];
		upper[k] = positions[start];
	}

	int i = start + 1;
	for ( ; i + 4 <= end; i += 4 )
	{
		for ( int k = 0; k < 4; ++k )
		{
			lower[k] = b2Min( lower[k], positions[i + k] );
			upper[k] = b2Max( upper[k], positions[i + k] );
		}
	}

	for ( ; i < end; ++i )
	{
		lower[0] = b2Min( lower[0], positions[i] );
		upper[0] = b2Max( upper[0], positions[i] );
	}

	b2AABB box;
	box.lowerBound = b2Min( b2Min( lower[0], lower[1] ), b2Min( lower[2], lower[3] ) );
	box.upperBound = b2Max( b2Max( upper[0], upper[1] ), b2Max( upper[2], upper[3] ) );
	return box;
}

// The grid cell of a coordinate, with the arithmetic and clamping of the keys (particle_sort.c). The
// map is monotone, so a particle inside an interval has a cell inside the cells of the interval ends.
static uint32_t b2GetParticleCell( float coordinate, double inverseCellSize, double lowerCell, uint32_t maxCell )
{
	double cell = floor( (double)coordinate * inverseCellSize ) - lowerCell;
	double maxCellValue = (double)maxCell;
	cell = cell > 0.0 ? ( cell < maxCellValue ? cell : maxCellValue ) : 0.0;
	return (uint32_t)cell;
}

// First index in [start, end) with keys[index] >= key
static int b2LowerBoundKey( const uint32_t* keys, int start, int end, uint32_t key )
{
	while ( start < end )
	{
		int mid = start + ( end - start ) / 2;
		if ( keys[mid] < key )
		{
			start = mid + 1;
		}
		else
		{
			end = mid;
		}
	}
	return start;
}

// Most candidates per strip that get a culled particle range, the rest test every particle
#define B2_PARTICLE_MAX_CULLED_CANDIDATES 32

// As LiquidFun UpdateBodyContacts, per strip. Iterating particles in the outer loop produces body
// contacts sorted by particle index, with shapes in query order. Particles are culled per row: the
// particles of a row that may be inside the grown box of a candidate are one key range.
void b2FindParticleBodyContactsStage( b2ParticleSystem* system, b2ParticleStepContext* context, int stripStart,
									  int stripEnd, int workerIndex )
{
	B2_UNUSED( workerIndex );

	b2World* world = context->world;
	const b2Vec2* positions = system->buffers.positions;
	const uint32_t* flags = system->buffers.flags;
	const uint32_t* keys = system->keys;
	const int* rowStarts = system->rowStarts.data;
	int rowCount = system->rowStarts.count - 1;
	int minorBits = system->minorBits;
	int majorIndex = system->majorAxis;
	int minorIndex = 1 - majorIndex;
	float diameter = system->diameter;
	float inverseDiameter = system->inverseDiameter;
	float particleInvMass = b2GetParticleInvMass( system );
	uint16_t worldId = world->worldId;

	// Cell ranges of the candidates, B2_NULL_INDEX major range for no culling
	uint32_t majorLower[B2_PARTICLE_MAX_CULLED_CANDIDATES], majorUpper[B2_PARTICLE_MAX_CULLED_CANDIDATES];
	uint32_t minorLower[B2_PARTICLE_MAX_CULLED_CANDIDATES], minorUpper[B2_PARTICLE_MAX_CULLED_CANDIDATES];
	int rangeStart[B2_PARTICLE_MAX_CULLED_CANDIDATES], rangeEnd[B2_PARTICLE_MAX_CULLED_CANDIDATES];

	for ( int stripIndex = stripStart; stripIndex < stripEnd; ++stripIndex )
	{
		const b2ParticleStrip* strip = system->strips.data + stripIndex;
		b2ParticleStripOutput* output = system->stripOutputs.data + stripIndex;
		b2Array_Clear( output->bodyContacts );
		b2Array_Clear( output->bodyContactBodies );

		b2AABB box = b2ComputeParticleBounds( positions, strip->start, strip->end );

		b2Vec2 extension = { diameter, diameter };
		box.lowerBound = b2Sub( box.lowerBound, extension );
		box.upperBound = b2Add( box.upperBound, extension );

		b2QueryParticleCandidates( world, system, output, box, 0.0f );

		int candidateCount = output->candidates.count;
		if ( candidateCount == 0 )
		{
			continue;
		}

		// Grow the particle search box of each shape by the diameter
		b2ParticleShapeCandidate* candidates = output->candidates.data;
		for ( int c = 0; c < candidateCount; ++c )
		{
			candidates[c].box.lowerBound = b2Sub( candidates[c].box.lowerBound, extension );
			candidates[c].box.upperBound = b2Add( candidates[c].box.upperBound, extension );
		}

		int culledCount = b2MinInt( candidateCount, B2_PARTICLE_MAX_CULLED_CANDIDATES );
		for ( int c = 0; c < culledCount; ++c )
		{
			b2AABB cb = candidates[c].box;
			if ( b2IsValidAABB( cb ) == false )
			{
				// Test every particle, as without culling
				majorLower[c] = 0;
				majorUpper[c] = UINT32_MAX;
				minorLower[c] = 0;
				minorUpper[c] = system->maxMinor;
				continue;
			}

			const float* lower = &cb.lowerBound.x;
			const float* upper = &cb.upperBound.x;
			majorLower[c] = b2GetParticleCell( lower[majorIndex], system->inverseCellSize, system->lowerMajorCell, system->maxMajor );
			majorUpper[c] = b2GetParticleCell( upper[majorIndex], system->inverseCellSize, system->lowerMajorCell, system->maxMajor );
			minorLower[c] = b2GetParticleCell( lower[minorIndex], system->inverseCellSize, system->lowerMinorCell, system->maxMinor );
			minorUpper[c] = b2GetParticleCell( upper[minorIndex], system->inverseCellSize, system->lowerMinorCell, system->maxMinor );
		}

		// First row of the strip
		int row = 0;
		{
			int lowRow = 0, highRow = rowCount;
			while ( lowRow < highRow )
			{
				int mid = lowRow + ( highRow - lowRow ) / 2;
				if ( rowStarts[mid] < strip->start )
				{
					lowRow = mid + 1;
				}
				else
				{
					highRow = mid;
				}
			}
			row = lowRow;
		}

		B2_ASSERT( rowStarts[row] == strip->start );

		for ( ; row < rowCount && rowStarts[row] < strip->end; ++row )
		{
			int rowStart = rowStarts[row];
			int rowEnd = rowStarts[row + 1];
			uint32_t major = keys[rowStart] >> minorBits;
			uint32_t rowKey = major << minorBits;

			// Union of the candidate ranges in this row
			int start = rowEnd;
			int end = rowStart;
			for ( int c = 0; c < culledCount; ++c )
			{
				if ( major < majorLower[c] || majorUpper[c] < major )
				{
					rangeStart[c] = rowEnd;
					rangeEnd[c] = rowEnd;
					continue;
				}

				rangeStart[c] = b2LowerBoundKey( keys, rowStart, rowEnd, rowKey | ( minorLower[c] + 1u ) );
				rangeEnd[c] = b2LowerBoundKey( keys, rangeStart[c], rowEnd, rowKey | ( minorUpper[c] + 2u ) );
				start = b2MinInt( start, rangeStart[c] );
				end = b2MaxInt( end, rangeEnd[c] );
			}

			if ( culledCount < candidateCount )
			{
				start = rowStart;
				end = rowEnd;
			}

			for ( int a = start; a < end; ++a )
			{
				b2Vec2 ap = positions[a];
				for ( int c = 0; c < candidateCount; ++c )
				{
					if ( c < culledCount && ( a < rangeStart[c] || rangeEnd[c] <= a ) )
					{
						continue;
					}

					const b2ParticleShapeCandidate* candidate = candidates + c;
					b2AABB cb = candidate->box;
					if ( ap.x < cb.lowerBound.x || cb.upperBound.x < ap.x || ap.y < cb.lowerBound.y ||
						 cb.upperBound.y < ap.y )
					{
						continue;
					}

					const b2Shape* shape = world->shapes.data + candidate->shapeId;
					float d;
					b2Vec2 n;
					b2ParticleShapeDistance( shape, candidate->transform, ap, &d, &n );
					if ( d < diameter )
					{
						float invAm = ( flags[a] & b2_wallParticle ) ? 0.0f : particleInvMass;
						b2Vec2 rp = b2Sub( ap, candidate->center );
						float rpn = b2Cross( rp, n );
						float invM = invAm + candidate->invMass + candidate->invInertia * rpn * rpn;

						b2ParticleBodyContact* contact = b2Array_Emplace( output->bodyContacts );
						contact->particleIndex = a;
						contact->shapeId = (b2ShapeId){ candidate->shapeId + 1, worldId, shape->generation };
						contact->weight = 1.0f - d * inverseDiameter;
						contact->normal = b2Neg( n );
						contact->mass = invM > 0.0f ? 1.0f / invM : 0.0f;
						b2Array_Push( output->bodyContactBodies, candidate->bodyId );
					}
				}
			}
		}
	}
}

// Refresh the cached body data of the body refs. Needed after bodies are woken because waking moves
// bodies between solver sets.
void b2RefreshParticleBodyRefs( b2World* world, b2ParticleSystem* system )
{
	b2SolverSet* awakeSet = b2Array_Get( world->solverSets, b2_awakeSet );
	for ( int i = 0; i < system->bodyRefs.count; ++i )
	{
		b2ParticleBodyRef* ref = system->bodyRefs.data + i;
		b2Body* body = b2Array_Get( world->bodies, ref->bodyId );
		b2SolverSet* set = b2Array_Get( world->solverSets, body->setIndex );
		b2BodySim* bodySim = b2Array_Get( set->bodySims, body->localIndex );
		ref->center = b2SubPos( bodySim->center, system->origin );
		ref->invMass = bodySim->invMass;
		ref->invInertia = bodySim->invInertia;
		ref->isDynamic = body->type == b2_dynamicBody;
		ref->state = body->setIndex == b2_awakeSet ? b2Array_Get( awakeSet->bodyStates, body->localIndex ) : NULL;
	}
}

typedef struct b2ParticleMergeContext
{
	b2ParticleSystem* system;
	int stripStart;
} b2ParticleMergeContext;

// Copy the contacts and body contacts of strips to their merged ranges
static void b2ParticleMergeTask( void* context, int start, int end, int workerIndex )
{
	B2_UNUSED( workerIndex );
	b2ParticleMergeContext* merge = context;
	b2ParticleSystem* system = merge->system;

	for ( int s = merge->stripStart + start; s < merge->stripStart + end; ++s )
	{
		const b2ParticleStrip* strip = system->strips.data + s;
		const b2ParticleStripOutput* output = system->stripOutputs.data + s;

		int count = strip->contactEnd - strip->contactStart;
		if ( count > 0 )
		{
			memcpy( system->contacts.data + strip->contactStart, output->contacts.data, count * sizeof( b2ParticleContact ) );
		}

		count = strip->bodyContactEnd - strip->bodyContactStart;
		if ( count > 0 )
		{
			memcpy( system->bodyContacts.data + strip->bodyContactStart, output->bodyContacts.data,
					count * sizeof( b2ParticleBodyContact ) );
		}
	}
}

// Serial: concatenate the per strip contacts in strip order, build the body refs and wake the
// touched bodies. This is the only place in the particle step that changes solver sets. The copies
// run in parallel over strips.
void b2MergeParticleContactsStage( b2ParticleSystem* system, b2ParticleStepContext* context, int stripStart,
								   int stripEnd, int workerIndex )
{
	B2_UNUSED( workerIndex );
	b2World* world = context->world;

	// Merged ranges of the strips
	int contactCount = 0;
	int bodyContactCount = 0;
	for ( int s = stripStart; s < stripEnd; ++s )
	{
		b2ParticleStrip* strip = system->strips.data + s;
		const b2ParticleStripOutput* output = system->stripOutputs.data + s;
		strip->contactStart = contactCount;
		contactCount += output->contacts.count;
		strip->contactEnd = contactCount;
		strip->bodyContactStart = bodyContactCount;
		bodyContactCount += output->bodyContacts.count;
		strip->bodyContactEnd = bodyContactCount;
	}

	// Geometric growth: b2Array_Resize reserves the exact count, which reallocated (and copied) the
	// large contact array nearly every iteration while a fluid compresses.
	b2Array_Grow( system->contacts, contactCount );
	b2Array_Grow( system->bodyContacts, bodyContactCount );
	b2Array_Grow( system->bodyContactRefs, bodyContactCount );
	b2Array_Grow( system->bodyContactImpulses, bodyContactCount );
	system->contacts.count = contactCount;
	system->bodyContacts.count = bodyContactCount;
	system->bodyContactRefs.count = bodyContactCount;
	system->bodyContactImpulses.count = bodyContactCount;
	b2Array_Clear( system->bodyRefs );

	b2ParticleMergeContext merge = { system, stripStart };
	b2ParticleParallelFor( world, b2ParticleMergeTask, &merge, stripEnd - stripStart, 1 );

	// Map body ids to body refs
	int bodyCapacity = world->bodies.count;
	if ( system->bodyRefMap.count < bodyCapacity )
	{
		int oldCount = system->bodyRefMap.count;
		b2Array_Resize( system->bodyRefMap, bodyCapacity );
		for ( int i = oldCount; i < bodyCapacity; ++i )
		{
			system->bodyRefMap.data[i] = B2_NULL_INDEX;
		}
	}

	int* bodyRefMap = system->bodyRefMap.data;
	for ( int s = stripStart; s < stripEnd; ++s )
	{
		const b2ParticleStrip* strip = system->strips.data + s;
		const b2ParticleStripOutput* output = system->stripOutputs.data + s;
		int bodyContactStart = strip->bodyContactStart;
		int count = strip->bodyContactEnd - bodyContactStart;
		for ( int k = 0; k < count; ++k )
		{
			int bodyId = output->bodyContactBodies.data[k];
			int refIndex = bodyRefMap[bodyId];
			if ( refIndex == B2_NULL_INDEX )
			{
				refIndex = system->bodyRefs.count;
				bodyRefMap[bodyId] = refIndex;
				b2ParticleBodyRef ref = { .bodyId = bodyId };
				b2Array_Push( system->bodyRefs, ref );
			}

			system->bodyContactRefs.data[bodyContactStart + k] = refIndex;
			system->bodyContactImpulses.data[bodyContactStart + k] = b2Vec2_zero;
		}
	}

	// Reset the map and wake the touched dynamic bodies, in body ref order
	for ( int i = 0; i < system->bodyRefs.count; ++i )
	{
		int bodyId = system->bodyRefs.data[i].bodyId;
		bodyRefMap[bodyId] = B2_NULL_INDEX;

		b2Body* body = b2Array_Get( world->bodies, bodyId );
		if ( body->type == b2_dynamicBody && body->setIndex >= b2_firstSleepingSet )
		{
			b2WakeBody( world, body );
		}
	}

	b2RefreshParticleBodyRefs( world, system );

	B2_VALIDATE( b2ValidateParticleLayout( system ) );
}
