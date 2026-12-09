// SPDX-FileCopyrightText: 2026 Erin Catto
// SPDX-License-Identifier: MIT

#include "core.h"
#include "particle_system.h"
#include "physics_world.h"

#include "box2d/collision.h"
#include "box2d/math_functions.h"

#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

// Particle queries. Like LiquidFun's proxy buffer, they use particles sorted by grid cell.
//
// Inside the step the keys of the spatial sort are current (positions are integrated at the end of
// the iteration), so in-step queries such as the barrier search use them directly. Outside the step
// the particles have moved since the sort, so a separate query index (keys and a sorted index order)
// is built on the first query and reused until the particle state changes (system->stamp).

// First index in [lo, hi) with keys[i] >= key
static int b2LowerBoundKey( const uint32_t* keys, int lo, int hi, uint32_t key )
{
	while ( lo < hi )
	{
		int mid = lo + ( hi - lo ) / 2;
		if ( keys[mid] < key )
		{
			lo = mid + 1;
		}
		else
		{
			hi = mid;
		}
	}
	return lo;
}

// Enumerate the particles in the cells of the particles a and b and in the cells around them, using the
// keys of the current iteration. As LiquidFun GetInsideBoundsEnumerator with the box of a and b.
void b2QueryParticleCellsInStep( const b2ParticleSystem* system, int indexA, int indexB, b2ParticleCellFcn* fcn,
								 void* context )
{
	const uint32_t* keys = system->keys;
	int count = system->count;
	int minorBits = system->minorBits;
	uint32_t minorMask = ( 1u << minorBits ) - 1u;

	uint32_t ka = keys[indexA];
	uint32_t kb = keys[indexB];
	int64_t majorA = ka >> minorBits;
	int64_t majorB = kb >> minorBits;
	int64_t minorA = ka & minorMask;
	int64_t minorB = kb & minorMask;

	// Cells are monotone in position (also when clamped), so the cells of the box of a and b are the
	// cells between the cells of a and b. LiquidFun adds one cell around the box.
	int64_t majorLo = ( majorA < majorB ? majorA : majorB ) - 1;
	int64_t majorHi = ( majorA > majorB ? majorA : majorB ) + 1;
	int64_t minorLo = ( minorA < minorB ? minorA : minorB ) - 1;
	int64_t minorHi = ( minorA > minorB ? minorA : minorB ) + 1;
	majorLo = majorLo < 0 ? 0 : majorLo;
	majorHi = majorHi > (int64_t)system->maxMajor ? (int64_t)system->maxMajor : majorHi;
	minorLo = minorLo < 0 ? 0 : minorLo;
	minorHi = minorHi > (int64_t)minorMask ? (int64_t)minorMask : minorHi;

	int start = 0;
	for ( int64_t major = majorLo; major <= majorHi; ++major )
	{
		uint32_t rowKey = (uint32_t)major << minorBits;
		uint32_t lowerKey = rowKey | (uint32_t)minorLo;
		uint32_t upperKey = rowKey | (uint32_t)minorHi;
		start = b2LowerBoundKey( keys, start, count, lowerKey );
		for ( int i = start; i < count && keys[i] <= upperKey; ++i )
		{
			if ( fcn( i, context ) == false )
			{
				return;
			}
		}
	}
}

void b2InvalidateParticleQueries( b2ParticleSystem* system )
{
	system->queryStamp = -1;
}

void b2FreeParticleQueryIndex( b2ParticleSystem* system )
{
	if ( system->queryCapacity > 0 )
	{
		b2Free( system->queryKeys, system->queryCapacity * (int)sizeof( uint32_t ) );
		b2Free( system->queryOrder, system->queryCapacity * (int)sizeof( int ) );
	}

	system->queryKeys = NULL;
	system->queryOrder = NULL;
	system->queryCapacity = 0;
	system->queryCount = 0;
	system->queryStamp = -1;
}

typedef struct b2QueryItem
{
	uint32_t key;
	int index;
} b2QueryItem;

static int b2CompareQueryItems( const void* a, const void* b )
{
	const b2QueryItem* itemA = a;
	const b2QueryItem* itemB = b;
	if ( itemA->key != itemB->key )
	{
		return itemA->key < itemB->key ? -1 : 1;
	}
	return itemA->index < itemB->index ? -1 : ( itemA->index > itemB->index ? 1 : 0 );
}

// Build the query index for the current positions. Same grid as the spatial sort: cells of one
// diameter aligned in the system frame, the major axis is the axis with more cells.
static void b2PrepareParticleQueryIndex( b2ParticleSystem* system )
{
	int count = system->count;
	if ( system->queryStamp == system->stamp && system->queryCount == count )
	{
		return;
	}

	if ( system->queryCapacity < count )
	{
		b2FreeParticleQueryIndex( system );
		int capacity = b2MaxInt( count, system->capacity );
		system->queryKeys = b2Alloc( capacity * (int)sizeof( uint32_t ) );
		system->queryOrder = b2Alloc( capacity * (int)sizeof( int ) );
		system->queryCapacity = capacity;
	}

	system->queryCount = count;
	system->queryStamp = system->stamp;
	if ( count == 0 )
	{
		return;
	}

	const b2Vec2* positions = system->buffers.positions;
	b2Vec2 lower = positions[0];
	b2Vec2 upper = positions[0];
	for ( int i = 1; i < count; ++i )
	{
		lower = b2Min( lower, positions[i] );
		upper = b2Max( upper, positions[i] );
	}

	double inverseCellSize = 1.0 / (double)system->diameter;
	double lowerCellX = floor( (double)lower.x * inverseCellSize );
	double lowerCellY = floor( (double)lower.y * inverseCellSize );
	double cellCountX = floor( (double)upper.x * inverseCellSize ) - lowerCellX + 1.0;
	double cellCountY = floor( (double)upper.y * inverseCellSize ) - lowerCellY + 1.0;

	int majorAxis = cellCountY > cellCountX ? 1 : 0;
	double minorCellCount = majorAxis == 0 ? cellCountY : cellCountX;
	int minorBits = 1;
	while ( minorBits < 30 && (double)( 1u << minorBits ) < minorCellCount )
	{
		minorBits += 1;
	}

	system->queryLowerX = lowerCellX;
	system->queryLowerY = lowerCellY;
	system->queryMajorAxis = majorAxis;
	system->queryMinorBits = minorBits;
	system->queryMaxMajor = (uint32_t)( ( 1ull << ( 32 - minorBits ) ) - 1ull );

	double maxMajor = (double)system->queryMaxMajor;
	double maxMinor = (double)( ( 1u << minorBits ) - 1u );
	double lowerMajor = majorAxis == 0 ? lowerCellX : lowerCellY;
	double lowerMinor = majorAxis == 0 ? lowerCellY : lowerCellX;

	b2QueryItem* items = b2Alloc( count * (int)sizeof( b2QueryItem ) );
	bool sorted = true;
	for ( int i = 0; i < count; ++i )
	{
		b2Vec2 p = positions[i];
		double majorCoordinate = majorAxis == 0 ? (double)p.x : (double)p.y;
		double minorCoordinate = majorAxis == 0 ? (double)p.y : (double)p.x;
		double major = floor( majorCoordinate * inverseCellSize ) - lowerMajor;
		double minor = floor( minorCoordinate * inverseCellSize ) - lowerMinor;
		major = major > 0.0 ? ( major < maxMajor ? major : maxMajor ) : 0.0;
		minor = minor > 0.0 ? ( minor < maxMinor ? minor : maxMinor ) : 0.0;
		items[i].key = ( (uint32_t)major << minorBits ) | (uint32_t)minor;
		items[i].index = i;
		if ( i > 0 && items[i].key < items[i - 1].key )
		{
			sorted = false;
		}
	}

	// Particles are sorted by cell at the start of each iteration, so this is usually sorted
	if ( sorted == false )
	{
		qsort( items, count, sizeof( b2QueryItem ), b2CompareQueryItems );
	}

	for ( int i = 0; i < count; ++i )
	{
		system->queryKeys[i] = items[i].key;
		system->queryOrder[i] = items[i].index;
	}

	b2Free( items, count * (int)sizeof( b2QueryItem ) );
}

// Cell coordinate in the query grid, clamped
static double b2QueryCell( double coordinate, double inverseCellSize, double lowerCell, double maxCell )
{
	double cell = floor( coordinate * inverseCellSize ) - lowerCell;
	return cell > 0.0 ? ( cell < maxCell ? cell : maxCell ) : 0.0;
}

// Enumerate the particles of the query index in the cells overlapping a box, with an extra margin of
// cells. The caller must test the particle positions.
static void b2QueryParticleCells( b2ParticleSystem* system, b2AABB box, int margin, b2ParticleCellFcn* fcn,
								  void* context )
{
	b2PrepareParticleQueryIndex( system );
	int count = system->queryCount;
	if ( count == 0 )
	{
		return;
	}

	double inverseCellSize = 1.0 / (double)system->diameter;
	int minorBits = system->queryMinorBits;
	double maxMajor = (double)system->queryMaxMajor;
	double maxMinor = (double)( ( 1u << minorBits ) - 1u );
	bool xMajor = system->queryMajorAxis == 0;
	double lowerMajor = xMajor ? system->queryLowerX : system->queryLowerY;
	double lowerMinor = xMajor ? system->queryLowerY : system->queryLowerX;
	double m = (double)margin;

	double majorLo =
		b2QueryCell( xMajor ? box.lowerBound.x : box.lowerBound.y, inverseCellSize, lowerMajor + m, maxMajor );
	double majorHi =
		b2QueryCell( xMajor ? box.upperBound.x : box.upperBound.y, inverseCellSize, lowerMajor - m, maxMajor );
	double minorLo =
		b2QueryCell( xMajor ? box.lowerBound.y : box.lowerBound.x, inverseCellSize, lowerMinor + m, maxMinor );
	double minorHi =
		b2QueryCell( xMajor ? box.upperBound.y : box.upperBound.x, inverseCellSize, lowerMinor - m, maxMinor );

	const uint32_t* keys = system->queryKeys;
	const int* order = system->queryOrder;
	int start = 0;
	for ( uint32_t major = (uint32_t)majorLo; major <= (uint32_t)majorHi; ++major )
	{
		uint32_t rowKey = major << minorBits;
		uint32_t lowerKey = rowKey | (uint32_t)minorLo;
		uint32_t upperKey = rowKey | (uint32_t)minorHi;
		start = b2LowerBoundKey( keys, start, count, lowerKey );
		for ( int i = start; i < count && keys[i] <= upperKey; ++i )
		{
			if ( fcn( order[i], context ) == false )
			{
				return;
			}
		}

		if ( major == UINT32_MAX )
		{
			break;
		}
	}
}

typedef struct b2OverlapAABBContext
{
	const b2Vec2* positions;
	b2AABB box;
	b2ParticleQueryFcn* fcn;
	void* userContext;
} b2OverlapAABBContext;

static bool b2OverlapAABBCallback( int index, void* context )
{
	b2OverlapAABBContext* oc = context;
	b2Vec2 p = oc->positions[index];

	// As LiquidFun QueryAABB
	if ( oc->box.lowerBound.x < p.x && p.x < oc->box.upperBound.x && oc->box.lowerBound.y < p.y &&
		 p.y < oc->box.upperBound.y )
	{
		return oc->fcn( index, oc->userContext );
	}

	return true;
}

static b2ParticleSystem* b2GetQueryParticleSystem( b2ParticleSystemId systemId )
{
	B2_ASSERT( b2ParticleSystem_IsValid( systemId ) );
	b2World* world = b2GetWorld( systemId.world0 );
	B2_ASSERT( world->locked == false );
	if ( world->locked )
	{
		return NULL;
	}

	return b2Array_Get( world->particleSystems, systemId.index1 - 1 );
}

// As LiquidFun QueryAABB
void b2ParticleSystem_OverlapAABB( b2ParticleSystemId systemId, b2AABB aabb, b2ParticleQueryFcn* fcn, void* context )
{
	B2_CHECK_INPUT( b2IsValidAABB( aabb ) );
	b2ParticleSystem* system = b2GetQueryParticleSystem( systemId );
	if ( system == NULL )
	{
		return;
	}

	b2OverlapAABBContext oc = { system->buffers.positions, aabb, fcn, context };
	b2QueryParticleCells( system, aabb, 0, b2OverlapAABBCallback, &oc );
}

static b2AABB b2ComputeProxyAABB( const b2ShapeProxy* proxy, b2Transform transform )
{
	b2Vec2 points[B2_MAX_POLYGON_VERTICES];
	for ( int i = 0; i < proxy->count; ++i )
	{
		points[i] = b2TransformPoint( transform, proxy->points[i] );
	}
	return b2MakeAABB( points, proxy->count, proxy->radius );
}

typedef struct b2OverlapShapeContext
{
	const b2Vec2* positions;
	const b2ShapeProxy* proxy;
	b2Polygon polygon;
	b2Transform transform;
	b2AABB box;
	b2ParticleQueryFcn* fcn;
	void* userContext;
	b2ParticleSystem* system;
	int destroyedCount;
} b2OverlapShapeContext;

static bool b2IsParticleInShape( const b2OverlapShapeContext* oc, int index )
{
	b2Vec2 p = oc->positions[index];
	if ( !( oc->box.lowerBound.x < p.x && p.x < oc->box.upperBound.x && oc->box.lowerBound.y < p.y &&
			p.y < oc->box.upperBound.y ) )
	{
		return false;
	}

	b2Vec2 localPoint = b2InvTransformPoint( oc->transform, p );
	return b2TestPointInProxy( oc->proxy, &oc->polygon, localPoint );
}

static bool b2OverlapShapeCallback( int index, void* context )
{
	b2OverlapShapeContext* oc = context;
	if ( b2IsParticleInShape( oc, index ) )
	{
		return oc->fcn( index, oc->userContext );
	}
	return true;
}

static bool b2IsValidParticleProxy( const b2ShapeProxy* shape )
{
	return shape != NULL && 0 < shape->count && shape->count <= B2_MAX_POLYGON_VERTICES && shape->radius >= 0.0f;
}

void b2ParticleSystem_OverlapShape( b2ParticleSystemId systemId, const b2ShapeProxy* shape, b2Transform transform,
									b2ParticleQueryFcn* fcn, void* context )
{
	B2_CHECK_INPUT( b2IsValidParticleProxy( shape ) );
	B2_CHECK_INPUT( b2IsValidTransform( transform ) );
	b2ParticleSystem* system = b2GetQueryParticleSystem( systemId );
	if ( system == NULL )
	{
		return;
	}

	b2OverlapShapeContext oc = { 0 };
	oc.positions = system->buffers.positions;
	oc.proxy = shape;
	oc.polygon = b2MakeProxyPolygon( shape );
	oc.transform = transform;
	oc.box = b2ComputeProxyAABB( shape, transform );
	oc.fcn = fcn;
	oc.userContext = context;
	b2QueryParticleCells( system, oc.box, 0, b2OverlapShapeCallback, &oc );
}

static bool b2DestroyInShapeCallback( int index, void* context )
{
	b2OverlapShapeContext* oc = context;
	if ( b2IsParticleInShape( oc, index ) )
	{
		b2ParticleSystem* system = oc->system;
		b2SetParticleFlagsInternal( system, index, system->buffers.flags[index] | b2_zombieParticle );
		oc->destroyedCount += 1;
	}
	return true;
}

// As LiquidFun DestroyParticlesInShape
int b2ParticleSystem_DestroyParticlesInShape( b2ParticleSystemId systemId, const b2ShapeProxy* shape,
											  b2Transform transform )
{
	B2_CHECK_INPUT_RETURN( b2IsValidParticleProxy( shape ), 0 );
	B2_CHECK_INPUT_RETURN( b2IsValidTransform( transform ), 0 );
	b2ParticleSystem* system = b2GetQueryParticleSystem( systemId );
	if ( system == NULL )
	{
		return 0;
	}

	b2OverlapShapeContext oc = { 0 };
	oc.positions = system->buffers.positions;
	oc.proxy = shape;
	oc.polygon = b2MakeProxyPolygon( shape );
	oc.transform = transform;
	oc.box = b2ComputeProxyAABB( shape, transform );
	oc.system = system;
	b2QueryParticleCells( system, oc.box, 0, b2DestroyInShapeCallback, &oc );
	return oc.destroyedCount;
}

typedef struct b2CastRayContext
{
	const b2Vec2* positions;
	float squaredDiameter;
	b2Vec2 point1;
	b2Vec2 v;
	float v2;
	float fraction;
	b2ParticleCastResultFcn* fcn;
	void* userContext;
} b2CastRayContext;

// As the loop of LiquidFun RayCast
static bool b2CastRayCallback( int index, void* context )
{
	b2CastRayContext* rc = context;
	b2Vec2 v = rc->v;
	float v2 = rc->v2;
	b2Vec2 p = b2Sub( rc->point1, rc->positions[index] );
	float pv = b2Dot( p, v );
	float p2 = b2Dot( p, p );
	float determinant = pv * pv - v2 * ( p2 - rc->squaredDiameter );
	if ( determinant >= 0.0f )
	{
		float sqrtDeterminant = sqrtf( determinant );

		// find a solution between 0 and fraction
		float t = ( -pv - sqrtDeterminant ) / v2;
		if ( t > rc->fraction )
		{
			return true;
		}
		if ( t < 0.0f )
		{
			t = ( -pv + sqrtDeterminant ) / v2;
			if ( t < 0.0f || t > rc->fraction )
			{
				return true;
			}
		}

		b2Vec2 n = b2Normalize( b2MulAdd( p, t, v ) );
		float f = rc->fcn( index, b2MulAdd( rc->point1, t, v ), n, t, rc->userContext );

		// As b2World_CastRay, -1 ignores the particle
		if ( f < 0.0f )
		{
			return true;
		}

		rc->fraction = b2MinFloat( rc->fraction, f );
		if ( rc->fraction <= 0.0f )
		{
			return false;
		}
	}

	return true;
}

// As LiquidFun RayCast. Particles are discs with a radius of one diameter, as LiquidFun.
void b2ParticleSystem_CastRay( b2ParticleSystemId systemId, b2Vec2 origin, b2Vec2 translation,
							   b2ParticleCastResultFcn* fcn, void* context )
{
	B2_CHECK_INPUT( b2IsValidVec2( origin ) );
	B2_CHECK_INPUT( b2IsValidVec2( translation ) );
	b2ParticleSystem* system = b2GetQueryParticleSystem( systemId );
	if ( system == NULL )
	{
		return;
	}

	b2Vec2 point2 = b2Add( origin, translation );
	b2AABB box = { b2Min( origin, point2 ), b2Max( origin, point2 ) };

	b2CastRayContext rc = { 0 };
	rc.positions = system->buffers.positions;
	rc.squaredDiameter = system->squaredDiameter;
	rc.point1 = origin;
	rc.v = translation;
	rc.v2 = b2Dot( translation, translation );
	rc.fraction = 1.0f;
	rc.fcn = fcn;
	rc.userContext = context;
	if ( rc.v2 == 0.0f )
	{
		return;
	}

	// As LiquidFun GetInsideBoundsEnumerator, one extra cell around the box
	b2QueryParticleCells( system, box, 1, b2CastRayCallback, &rc );
}

// As LiquidFun ComputeCollisionEnergy, using the contacts of the last step
float b2ParticleSystem_ComputeCollisionEnergy( b2ParticleSystemId systemId )
{
	b2ParticleSystem* system = b2GetParticleSystemFromId( systemId );
	const b2Vec2* velocities = system->buffers.velocities;
	float sum_v2 = 0.0f;
	for ( int k = 0; k < system->contacts.count; k++ )
	{
		const b2ParticleContact* contact = system->contacts.data + k;
		int a = contact->indexA;
		int b = contact->indexB;
		b2Vec2 n = contact->normal;
		b2Vec2 v = b2Sub( velocities[b], velocities[a] );
		float vn = b2Dot( v, n );
		if ( vn < 0.0f )
		{
			sum_v2 += vn * vn;
		}
	}
	return 0.5f * b2GetParticleMass( system ) * sum_v2;
}
