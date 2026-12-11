// SPDX-FileCopyrightText: 2026 Erin Catto
// SPDX-License-Identifier: MIT

#include "arena_allocator.h"
#include "core.h"
#include "particle_system.h"
#include "physics_world.h"

#include "box2d/math_functions.h"

#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

// Pairs and triads, as LiquidFun. Pairs connect spring and barrier particles, triads connect elastic
// particles. They are made from the particle contacts (pairs) and from a rasterized Voronoi diagram
// (triads) when groups are created or joined, and when reactive particles are present.
//
// Pairs and triads have no spatial locality, so the stages that use them are serial. They hold
// particle indices that are remapped when particles are re-sorted or removed. Pairs are kept with
// indexA < indexB and triads with indexA < indexB < indexC.

// Voronoi diagram, as LiquidFun b2VoronoiDiagram

typedef struct b2VoronoiGenerator
{
	b2Vec2 center;
	int tag;
	bool necessary;
} b2VoronoiGenerator;

typedef struct b2VoronoiTask
{
	int x, y, i;
	int generator;
} b2VoronoiTask;

// FIFO queue, as LiquidFun b2StackQueue
typedef struct b2VoronoiQueue
{
	b2VoronoiTask* buffer;
	int front;
	int back;
	int capacity;
} b2VoronoiQueue;

static void b2VoronoiPush( b2VoronoiQueue* queue, int x, int y, int i, int generator )
{
	if ( queue->back >= queue->capacity )
	{
		int count = queue->back - queue->front;
		memmove( queue->buffer, queue->buffer + queue->front, count * sizeof( b2VoronoiTask ) );
		queue->back = count;
		queue->front = 0;

		if ( queue->back >= queue->capacity )
		{
			int newCapacity = queue->capacity > 0 ? 2 * queue->capacity : 64;
			queue->buffer = b2GrowAlloc( queue->buffer, queue->capacity * (int)sizeof( b2VoronoiTask ),
										 newCapacity * (int)sizeof( b2VoronoiTask ) );
			queue->capacity = newCapacity;
		}
	}

	queue->buffer[queue->back] = (b2VoronoiTask){ x, y, i, generator };
	queue->back += 1;
}

typedef struct b2VoronoiDiagram
{
	b2VoronoiGenerator* generators;
	int generatorCount;
	int countX, countY;

	// Generator index per cell, B2_NULL_INDEX if none
	int* diagram;
} b2VoronoiDiagram;

// As LiquidFun b2VoronoiDiagram::Generate
static void b2GenerateVoronoiDiagram( b2VoronoiDiagram* vd, float radius, float margin )
{
	float inverseRadius = 1.0f / radius;
	b2Vec2 lower = { FLT_MAX, FLT_MAX };
	b2Vec2 upper = { -FLT_MAX, -FLT_MAX };
	int necessaryCount = 0;
	for ( int k = 0; k < vd->generatorCount; k++ )
	{
		b2VoronoiGenerator* g = vd->generators + k;
		if ( g->necessary )
		{
			lower = b2Min( lower, g->center );
			upper = b2Max( upper, g->center );
			necessaryCount += 1;
		}
	}

	if ( necessaryCount == 0 )
	{
		// LiquidFun has undefined behavior here
		vd->countX = 0;
		vd->countY = 0;
		vd->diagram = NULL;
		return;
	}

	lower.x -= margin;
	lower.y -= margin;
	upper.x += margin;
	upper.y += margin;
	vd->countX = 1 + (int)( inverseRadius * ( upper.x - lower.x ) );
	vd->countY = 1 + (int)( inverseRadius * ( upper.y - lower.y ) );
	int countX = vd->countX;
	int countY = vd->countY;
	int cellCount = countX * countY;
	vd->diagram = b2Alloc( cellCount * (int)sizeof( int ) );
	int* diagram = vd->diagram;
	for ( int i = 0; i < cellCount; i++ )
	{
		diagram[i] = B2_NULL_INDEX;
	}

	// (4 * countX * countY) is the queue capacity that is experimentally known to be necessary and
	// sufficient for general particle distributions.
	b2VoronoiQueue queue = { 0 };
	queue.capacity = 4 * cellCount;
	queue.buffer = b2Alloc( queue.capacity * (int)sizeof( b2VoronoiTask ) );

	for ( int k = 0; k < vd->generatorCount; k++ )
	{
		b2VoronoiGenerator* g = vd->generators + k;
		g->center = b2MulSV( inverseRadius, b2Sub( g->center, lower ) );
		int x = (int)g->center.x;
		int y = (int)g->center.y;
		if ( x >= 0 && y >= 0 && x < countX && y < countY )
		{
			b2VoronoiPush( &queue, x, y, x + y * countX, k );
		}
	}

	while ( queue.front < queue.back )
	{
		b2VoronoiTask task = queue.buffer[queue.front];
		queue.front += 1;
		int x = task.x;
		int y = task.y;
		int i = task.i;
		int g = task.generator;
		if ( diagram[i] == B2_NULL_INDEX )
		{
			diagram[i] = g;
			if ( x > 0 )
			{
				b2VoronoiPush( &queue, x - 1, y, i - 1, g );
			}
			if ( y > 0 )
			{
				b2VoronoiPush( &queue, x, y - 1, i - countX, g );
			}
			if ( x < countX - 1 )
			{
				b2VoronoiPush( &queue, x + 1, y, i + 1, g );
			}
			if ( y < countY - 1 )
			{
				b2VoronoiPush( &queue, x, y + 1, i + countX, g );
			}
		}
	}

	for ( int y = 0; y < countY; y++ )
	{
		for ( int x = 0; x < countX - 1; x++ )
		{
			int i = x + y * countX;
			int a = diagram[i];
			int b = diagram[i + 1];
			if ( a != b )
			{
				b2VoronoiPush( &queue, x, y, i, b );
				b2VoronoiPush( &queue, x + 1, y, i + 1, a );
			}
		}
	}

	for ( int y = 0; y < countY - 1; y++ )
	{
		for ( int x = 0; x < countX; x++ )
		{
			int i = x + y * countX;
			int a = diagram[i];
			int b = diagram[i + countX];
			if ( a != b )
			{
				b2VoronoiPush( &queue, x, y, i, b );
				b2VoronoiPush( &queue, x, y + 1, i + countX, a );
			}
		}
	}

	while ( queue.front < queue.back )
	{
		b2VoronoiTask task = queue.buffer[queue.front];
		queue.front += 1;
		int x = task.x;
		int y = task.y;
		int i = task.i;
		int k = task.generator;
		int a = diagram[i];
		int b = k;
		if ( a != b && a != B2_NULL_INDEX && b != B2_NULL_INDEX )
		{
			const b2VoronoiGenerator* ga = vd->generators + a;
			const b2VoronoiGenerator* gb = vd->generators + b;
			float ax = ga->center.x - (float)x;
			float ay = ga->center.y - (float)y;
			float bx = gb->center.x - (float)x;
			float by = gb->center.y - (float)y;
			float a2 = ax * ax + ay * ay;
			float b2 = bx * bx + by * by;
			if ( a2 > b2 )
			{
				diagram[i] = b;
				if ( x > 0 )
				{
					b2VoronoiPush( &queue, x - 1, y, i - 1, b );
				}
				if ( y > 0 )
				{
					b2VoronoiPush( &queue, x, y - 1, i - countX, b );
				}
				if ( x < countX - 1 )
				{
					b2VoronoiPush( &queue, x + 1, y, i + 1, b );
				}
				if ( y < countY - 1 )
				{
					b2VoronoiPush( &queue, x, y + 1, i + countX, b );
				}
			}
		}
	}

	b2Free( queue.buffer, queue.capacity * (int)sizeof( b2VoronoiTask ) );
}

static void b2DestroyVoronoiDiagram( b2VoronoiDiagram* vd )
{
	if ( vd->diagram != NULL )
	{
		b2Free( vd->diagram, vd->countX * vd->countY * (int)sizeof( int ) );
		vd->diagram = NULL;
	}
}

// Connection filters, as LiquidFun ConnectionFilter and its subclasses

static bool b2IsInConnectionSet( const b2ParticleSystem* system, b2ParticleConnectionFilter filter, int index,
								 int joinGroupB )
{
	int groupIndex = system->buffers.groupIndices[index];
	switch ( filter.kind )
	{
		case b2_particleConnectAll:
			return groupIndex == filter.groupIndex;
		case b2_particleConnectJoin:
			return groupIndex == filter.groupIndex || groupIndex == joinGroupB;
		case b2_particleConnectReactive:
		default:
			return true;
	}
}

static bool b2IsConnectionNecessary( const b2ParticleSystem* system, b2ParticleConnectionFilter filter, int index )
{
	if ( filter.kind == b2_particleConnectReactive )
	{
		return ( system->buffers.flags[index] & b2_reactiveParticle ) != 0;
	}
	return true;
}

static bool b2ShouldCreatePair( const b2ParticleSystem* system, b2ParticleConnectionFilter filter, int a, int b )
{
	if ( filter.kind == b2_particleConnectJoin )
	{
		bool inA = system->buffers.groupIndices[a] == filter.groupIndex;
		bool inB = system->buffers.groupIndices[b] == filter.groupIndex;
		return inA != inB;
	}
	return true;
}

static bool b2ShouldCreateTriad( const b2ParticleSystem* system, b2ParticleConnectionFilter filter, int a, int b,
								 int c )
{
	if ( filter.kind == b2_particleConnectJoin )
	{
		const int* groupIndices = system->buffers.groupIndices;
		int g = filter.groupIndex;
		bool anyA = groupIndices[a] == g || groupIndices[b] == g || groupIndices[c] == g;
		bool anyB = groupIndices[a] != g || groupIndices[b] != g || groupIndices[c] != g;
		return anyA && anyB;
	}
	return true;
}

// As LiquidFun ParticleCanBeConnected
static bool b2ParticleCanBeConnected( b2World* world, uint32_t flags, int groupIndex )
{
	if ( flags & ( b2_wallParticle | b2_springParticle | b2_elasticParticle ) )
	{
		return true;
	}

	if ( groupIndex != B2_NULL_INDEX )
	{
		const b2ParticleGroup* group = world->particleGroups.data + groupIndex;
		return ( group->groupFlags & b2_rigidParticleGroup ) != 0;
	}

	return false;
}

static float b2GetGroupStrength( b2World* world, int groupIndex )
{
	return groupIndex != B2_NULL_INDEX ? world->particleGroups.data[groupIndex].strength : 1.0f;
}

// Stable merge sorts of pairs and triads by indices, as LiquidFun std::stable_sort with
// ComparePairIndices and CompareTriadIndices.

static bool b2PairLess( const b2ParticlePair* a, const b2ParticlePair* b )
{
	if ( a->indexA != b->indexA )
	{
		return a->indexA < b->indexA;
	}
	return a->indexB < b->indexB;
}

static bool b2TriadLess( const b2ParticleTriad* a, const b2ParticleTriad* b )
{
	if ( a->indexA != b->indexA )
	{
		return a->indexA < b->indexA;
	}
	if ( a->indexB != b->indexB )
	{
		return a->indexB < b->indexB;
	}
	return a->indexC < b->indexC;
}

#define B2_DEFINE_STABLE_SORT( NAME, TYPE, LESS )                                                                      \
	static void NAME( TYPE* items, int count )                                                                         \
	{                                                                                                                  \
		if ( count < 2 )                                                                                               \
		{                                                                                                              \
			return;                                                                                                    \
		}                                                                                                              \
		TYPE* temp = b2Alloc( count * (int)sizeof( TYPE ) );                                                           \
		TYPE* src = items;                                                                                             \
		TYPE* dst = temp;                                                                                              \
		for ( int width = 1; width < count; width *= 2 )                                                               \
		{                                                                                                              \
			for ( int lo = 0; lo < count; lo += 2 * width )                                                            \
			{                                                                                                          \
				int mid = b2MinInt( lo + width, count );                                                               \
				int hi = b2MinInt( lo + 2 * width, count );                                                            \
				int i = lo, j = mid, k = lo;                                                                           \
				while ( i < mid && j < hi )                                                                            \
				{                                                                                                      \
					dst[k++] = LESS( src + j, src + i ) ? src[j++] : src[i++];                                         \
				}                                                                                                      \
				while ( i < mid )                                                                                      \
				{                                                                                                      \
					dst[k++] = src[i++];                                                                               \
				}                                                                                                      \
				while ( j < hi )                                                                                       \
				{                                                                                                      \
					dst[k++] = src[j++];                                                                               \
				}                                                                                                      \
			}                                                                                                          \
			TYPE* t = src;                                                                                             \
			src = dst;                                                                                                 \
			dst = t;                                                                                                   \
		}                                                                                                              \
		if ( src != items )                                                                                            \
		{                                                                                                              \
			memcpy( items, src, count * sizeof( TYPE ) );                                                              \
		}                                                                                                              \
		b2Free( temp, count * (int)sizeof( TYPE ) );                                                                   \
	}

B2_DEFINE_STABLE_SORT( b2StableSortPairs, b2ParticlePair, b2PairLess )
B2_DEFINE_STABLE_SORT( b2StableSortTriads, b2ParticleTriad, b2TriadLess )

#undef B2_DEFINE_STABLE_SORT

// Keep indexA < indexB. A pair is symmetric in its particles.
static void b2NormalizePair( b2ParticlePair* pair )
{
	if ( pair->indexA > pair->indexB )
	{
		int t = pair->indexA;
		pair->indexA = pair->indexB;
		pair->indexB = t;
	}
}

static void b2SwapTriadVertices( b2ParticleTriad* t, int i, int j )
{
	int* indices[3] = { &t->indexA, &t->indexB, &t->indexC };
	b2Vec2* points[3] = { &t->pa, &t->pb, &t->pc };
	float* angles[3] = { &t->ka, &t->kb, &t->kc };
	B2_SWAP( *indices[i], *indices[j] );
	B2_SWAP( *points[i], *points[j] );
	B2_SWAP( *angles[i], *angles[j] );

	// An odd permutation flips the orientation
	t->s = -t->s;
}

// Keep indexA < indexB < indexC. The vertex data moves with the indices.
static void b2NormalizeTriad( b2ParticleTriad* t )
{
	if ( t->indexA > t->indexB )
	{
		b2SwapTriadVertices( t, 0, 1 );
	}
	if ( t->indexB > t->indexC )
	{
		b2SwapTriadVertices( t, 1, 2 );
	}
	if ( t->indexA > t->indexB )
	{
		b2SwapTriadVertices( t, 0, 1 );
	}
}

typedef struct b2ContactSetItem
{
	uint64_t key;
	int index;
} b2ContactSetItem;

static int b2CompareContactSetItems( const void* a, const void* b )
{
	const b2ContactSetItem* itemA = a;
	const b2ContactSetItem* itemB = b;
	if ( itemA->key != itemB->key )
	{
		return itemA->key < itemB->key ? -1 : 1;
	}
	return itemA->index < itemB->index ? -1 : ( itemA->index > itemB->index ? 1 : 0 );
}

static int b2CompareContacts( const void* a, const void* b )
{
	const b2ParticleContact* contactA = a;
	const b2ParticleContact* contactB = b;
	if ( contactA->indexA != contactB->indexA )
	{
		return contactA->indexA < contactB->indexA ? -1 : 1;
	}
	return contactA->indexB < contactB->indexB ? -1 : ( contactA->indexB > contactB->indexB ? 1 : 0 );
}

static void b2AddSetContact( const b2ParticleSystem* system, int a, int b, float range,
							 b2Array( b2ParticleContact ) * contacts )
{
	if ( a > b )
	{
		int t = a;
		a = b;
		b = t;
	}

	const uint32_t* flags = system->buffers.flags;
	uint32_t contactFlags = flags[a] | flags[b];

	// As LiquidFun UpdateContacts( true )
	if ( contactFlags & b2_zombieParticle )
	{
		return;
	}

	// The same arithmetic as b2ParticleContactRun. A range beyond the diameter (gum bonds) gives
	// negative weights.
	float diameter = system->diameter;
	float squaredRange = range * range;
	float inverseDiameter = 1.0f / diameter;
	b2Vec2 d = b2Sub( system->buffers.positions[b], system->buffers.positions[a] );
	float distanceSquared = d.x * d.x + d.y * d.y;
	if ( distanceSquared >= squaredRange )
	{
		return;
	}

	b2ParticleContact* contact = b2Array_Emplace( *contacts );
	contact->indexA = a;
	contact->indexB = b;
	contact->flags = contactFlags;
	if ( distanceSquared > 0.0f )
	{
		float invDistance = 1.0f / sqrtf( distanceSquared );
		contact->weight = 1.0f - distanceSquared * invDistance * inverseDiameter;
		contact->normal = (b2Vec2){ invDistance * d.x, invDistance * d.y };
	}
	else
	{
		contact->weight = 1.0f;
		contact->normal = b2Vec2_zero;
	}
}

// Find the contacts among a set of particles outside the step, for group creation, join and split.
// The contacts have indexA < indexB and are sorted by (indexA, indexB). Contacts with zombies are
// skipped as LiquidFun UpdateContacts( true ). Pairs closer than range are found, the diameter for
// contacts.
void b2FindParticleContactsInSetRange( b2World* world, b2ParticleSystem* system, const int* indices, int count,
									   float range, b2Array( b2ParticleContact ) * contacts )
{
	b2Array_Clear( *contacts );
	if ( count < 2 )
	{
		return;
	}

	const b2Vec2* positions = system->buffers.positions;
	double inverseCellSize = 1.0 / (double)range;

	double lowerX = DBL_MAX, lowerY = DBL_MAX;
	for ( int k = 0; k < count; ++k )
	{
		b2Vec2 p = positions[indices[k]];
		lowerX = fmin( lowerX, floor( (double)p.x * inverseCellSize ) );
		lowerY = fmin( lowerY, floor( (double)p.y * inverseCellSize ) );
	}

	b2ContactSetItem* items = b2StackAlloc( &world->stack, count * (int)sizeof( b2ContactSetItem ), "particle set" );
	for ( int k = 0; k < count; ++k )
	{
		b2Vec2 p = positions[indices[k]];
		double x = floor( (double)p.x * inverseCellSize ) - lowerX + 1.0;
		double y = floor( (double)p.y * inverseCellSize ) - lowerY;
		x = x < 4294967294.0 ? x : 4294967294.0;
		y = y < 4294967294.0 ? y : 4294967294.0;
		items[k].key = ( (uint64_t)y << 32 ) | (uint64_t)x;
		items[k].index = indices[k];
	}

	qsort( items, count, sizeof( b2ContactSetItem ), b2CompareContactSetItems );

	uint64_t rowStep = 1ull << 32;
	int next = 0;
	for ( int i = 0; i < count; ++i )
	{
		uint64_t key = items[i].key;

		// The rest of this cell and the next cell in this row
		for ( int j = i + 1; j < count && items[j].key <= key + 1; ++j )
		{
			b2AddSetContact( system, items[i].index, items[j].index, range, contacts );
		}

		// Cells x - 1 .. x + 1 of the next row
		uint64_t lowerKey = key + rowStep - 1;
		uint64_t upperKey = key + rowStep + 1;
		while ( next < count && items[next].key < lowerKey )
		{
			next += 1;
		}

		for ( int j = next; j < count && items[j].key <= upperKey; ++j )
		{
			b2AddSetContact( system, items[i].index, items[j].index, range, contacts );
		}
	}

	b2StackFree( &world->stack, items );

	qsort( contacts->data, contacts->count, sizeof( b2ParticleContact ), b2CompareContacts );
}

void b2FindParticleContactsInSet( b2World* world, b2ParticleSystem* system, const int* indices, int count,
								  b2Array( b2ParticleContact ) * contacts )
{
	b2FindParticleContactsInSetRange( world, system, indices, count, system->diameter, contacts );
}

// Remove consecutive duplicates, keeping the first, as LiquidFun b2GrowableBuffer::Unique
static int b2UniquePairs( b2ParticlePair* pairs, int count )
{
	if ( count == 0 )
	{
		return 0;
	}

	int write = 1;
	for ( int i = 1; i < count; ++i )
	{
		const b2ParticlePair* last = pairs + write - 1;
		if ( pairs[i].indexA == last->indexA && pairs[i].indexB == last->indexB )
		{
			continue;
		}
		pairs[write++] = pairs[i];
	}
	return write;
}

static int b2UniqueTriads( b2ParticleTriad* triads, int count )
{
	if ( count == 0 )
	{
		return 0;
	}

	int write = 1;
	for ( int i = 1; i < count; ++i )
	{
		const b2ParticleTriad* last = triads + write - 1;
		if ( triads[i].indexA == last->indexA && triads[i].indexB == last->indexB && triads[i].indexC == last->indexC )
		{
			continue;
		}
		triads[write++] = triads[i];
	}
	return write;
}

// The particle set of a filter: the group of b2_particleConnectAll, groups A and B of a join, or all
// particles for reactive particles. For a join, the second group is passed separately.
typedef struct b2ConnectionContext
{
	b2World* world;
	b2ParticleSystem* system;
	b2ParticleConnectionFilter filter;
} b2ConnectionContext;

// As LiquidFun UpdateTriadsCallback
static void b2AddTriad( b2ConnectionContext* context, int a, int b, int c )
{
	b2ParticleSystem* system = context->system;
	b2World* world = context->world;
	const uint32_t* flags = system->buffers.flags;
	uint32_t af = flags[a];
	uint32_t bf = flags[b];
	uint32_t cf = flags[c];

	if ( ( ( af | bf | cf ) & B2_PARTICLE_TRIAD_FLAGS ) == 0 ||
		 b2ShouldCreateTriad( system, context->filter, a, b, c ) == false )
	{
		return;
	}

	const b2Vec2* positions = system->buffers.positions;
	b2Vec2 pa = positions[a];
	b2Vec2 pb = positions[b];
	b2Vec2 pc = positions[c];
	b2Vec2 dab = b2Sub( pa, pb );
	b2Vec2 dbc = b2Sub( pb, pc );
	b2Vec2 dca = b2Sub( pc, pa );
	float maxDistanceSquared = B2_MAX_TRIAD_DISTANCE_SQUARED * system->squaredDiameter;
	if ( b2Dot( dab, dab ) > maxDistanceSquared || b2Dot( dbc, dbc ) > maxDistanceSquared ||
		 b2Dot( dca, dca ) > maxDistanceSquared )
	{
		return;
	}

	const int* groupIndices = system->buffers.groupIndices;
	b2ParticleTriad* triad = b2Array_Emplace( system->triads );
	triad->indexA = a;
	triad->indexB = b;
	triad->indexC = c;
	triad->flags = af | bf | cf;
	triad->strength = b2MinFloat(
		b2MinFloat( b2GetGroupStrength( world, groupIndices[a] ), b2GetGroupStrength( world, groupIndices[b] ) ),
		b2GetGroupStrength( world, groupIndices[c] ) );
	b2Vec2 midPoint = b2MulSV( 1.0f / 3.0f, b2Add( b2Add( pa, pb ), pc ) );
	triad->pa = b2Sub( pa, midPoint );
	triad->pb = b2Sub( pb, midPoint );
	triad->pc = b2Sub( pc, midPoint );
	triad->ka = -b2Dot( dca, dab );
	triad->kb = -b2Dot( dab, dbc );
	triad->kc = -b2Dot( dbc, dca );
	triad->s = b2Cross( pa, pb ) + b2Cross( pb, pc ) + b2Cross( pc, pa );
	b2NormalizeTriad( triad );
}

// As LiquidFun UpdatePairsAndTriads. The particle set is defined by the filter (see
// b2IsInConnectionSet) instead of an index range. For b2_particleConnectJoin, joinGroupB is the second
// group. contacts must hold the contacts among the particles of the set.
static void b2UpdatePairsAndTriadsInternal( b2World* world, b2ParticleSystem* system, b2ParticleConnectionFilter filter,
											int joinGroupB, const b2ParticleContact* contacts, int contactCount )
{
	// Create pairs or triads.
	// All particles in each pair/triad should satisfy the following:
	// * are in the set
	// * don't have b2_zombieParticle
	// * ParticleCanBeConnected returns true
	// * ShouldCreatePair/ShouldCreateTriad returns true
	// Any particles in each pair/triad should satisfy the following:
	// * filter.IsNeeded returns true
	// * have one of k_pairFlags/k_triadsFlags
	int count = system->count;
	const uint32_t* flags = system->buffers.flags;
	const int* groupIndices = system->buffers.groupIndices;
	const b2Vec2* positions = system->buffers.positions;

	uint32_t particleFlags = 0;
	for ( int i = 0; i < count; i++ )
	{
		if ( b2IsInConnectionSet( system, filter, i, joinGroupB ) )
		{
			particleFlags |= flags[i];
		}
	}

	if ( particleFlags & B2_PARTICLE_PAIR_FLAGS )
	{
		for ( int k = 0; k < contactCount; k++ )
		{
			const b2ParticleContact* contact = contacts + k;
			int a = contact->indexA;
			int b = contact->indexB;
			uint32_t af = flags[a];
			uint32_t bf = flags[b];
			int groupA = groupIndices[a];
			int groupB = groupIndices[b];
			if ( b2IsInConnectionSet( system, filter, a, joinGroupB ) &&
				 b2IsInConnectionSet( system, filter, b, joinGroupB ) && ( ( af | bf ) & b2_zombieParticle ) == 0 &&
				 ( ( af | bf ) & B2_PARTICLE_PAIR_FLAGS ) &&
				 ( b2IsConnectionNecessary( system, filter, a ) || b2IsConnectionNecessary( system, filter, b ) ) &&
				 b2ParticleCanBeConnected( world, af, groupA ) && b2ParticleCanBeConnected( world, bf, groupB ) &&
				 b2ShouldCreatePair( system, filter, a, b ) )
			{
				b2ParticlePair* pair = b2Array_Emplace( system->pairs );
				pair->indexA = a;
				pair->indexB = b;
				pair->flags = contact->flags;
				pair->strength = b2MinFloat( b2GetGroupStrength( world, groupA ), b2GetGroupStrength( world, groupB ) );
				pair->distance = b2Distance( positions[a], positions[b] );
				b2NormalizePair( pair );
			}
		}

		b2StableSortPairs( system->pairs.data, system->pairs.count );
		system->pairs.count = b2UniquePairs( system->pairs.data, system->pairs.count );
	}

	if ( particleFlags & B2_PARTICLE_TRIAD_FLAGS )
	{
		b2VoronoiDiagram diagram = { 0 };
		diagram.generators = b2Alloc( b2MaxInt( 1, count ) * (int)sizeof( b2VoronoiGenerator ) );
		for ( int i = 0; i < count; i++ )
		{
			uint32_t f = flags[i];
			if ( b2IsInConnectionSet( system, filter, i, joinGroupB ) && ( f & b2_zombieParticle ) == 0 &&
				 b2ParticleCanBeConnected( world, f, groupIndices[i] ) )
			{
				b2VoronoiGenerator* g = diagram.generators + diagram.generatorCount++;
				g->center = positions[i];
				g->tag = i;
				g->necessary = b2IsConnectionNecessary( system, filter, i );
			}
		}

		float stride = b2GetParticleStride( system );
		b2GenerateVoronoiDiagram( &diagram, stride / 2.0f, stride * 2.0f );

		// As LiquidFun b2VoronoiDiagram::GetNodes
		b2ConnectionContext context = { world, system, filter };
		int countX = diagram.countX;
		int countY = diagram.countY;
		const int* cells = diagram.diagram;
		const b2VoronoiGenerator* generators = diagram.generators;
		for ( int y = 0; y < countY - 1; y++ )
		{
			for ( int x = 0; x < countX - 1; x++ )
			{
				int i = x + y * countX;
				int a = cells[i];
				int b = cells[i + 1];
				int c = cells[i + countX];
				int d = cells[i + 1 + countX];
				if ( a == B2_NULL_INDEX || b == B2_NULL_INDEX || c == B2_NULL_INDEX || d == B2_NULL_INDEX )
				{
					continue;
				}

				if ( b != c )
				{
					if ( a != b && a != c &&
						 ( generators[a].necessary || generators[b].necessary || generators[c].necessary ) )
					{
						b2AddTriad( &context, generators[a].tag, generators[b].tag, generators[c].tag );
					}
					if ( d != b && d != c &&
						 ( generators[b].necessary || generators[d].necessary || generators[c].necessary ) )
					{
						b2AddTriad( &context, generators[b].tag, generators[d].tag, generators[c].tag );
					}
				}
			}
		}

		b2DestroyVoronoiDiagram( &diagram );
		b2Free( diagram.generators, b2MaxInt( 1, count ) * (int)sizeof( b2VoronoiGenerator ) );

		b2StableSortTriads( system->triads.data, system->triads.count );
		system->triads.count = b2UniqueTriads( system->triads.data, system->triads.count );
	}
}

// True if a contact between a and b may be connected under the filter, as the set and pair conditions
// of LiquidFun UpdatePairsAndTriads. Used for gum bonds made at group creation and join.
bool b2ShouldConnectParticles( const b2ParticleSystem* system, b2ParticleConnectionFilter filter, int a, int b,
							   int joinGroupB )
{
	return b2IsInConnectionSet( system, filter, a, joinGroupB ) &&
		   b2IsInConnectionSet( system, filter, b, joinGroupB ) && b2ShouldCreatePair( system, filter, a, b );
}

void b2UpdatePairsAndTriads( b2World* world, b2ParticleSystem* system, b2ParticleConnectionFilter filter,
							 int joinGroupB, const b2ParticleContact* contacts, int contactCount )
{
	b2UpdatePairsAndTriadsInternal( world, system, filter, joinGroupB, contacts, contactCount );
}

// Remap after the spatial sort. permutation maps new index -> old index.
void b2RemapParticlesAfterSort( b2ParticleSystem* system, const int* permutation )
{
	int count = system->count;
	b2ParticleBuffers* p = &system->buffers;

	// Handles: the per particle handle buffer was gathered, update the handle table
	if ( p->handles != NULL )
	{
		int* handleIndices = system->handleIndices.data;
		for ( int i = 0; i < count; ++i )
		{
			int handle = p->handles[i];
			if ( handle != B2_NULL_INDEX )
			{
				handleIndices[handle] = i;
			}
		}
	}

	bool needsInverse = system->pairs.count > 0 || system->triads.count > 0 || system->pendingForces.count > 0 ||
						system->indexByExpirationTime != NULL || system->gumBonds.count > 0;
	if ( needsInverse == false )
	{
		return;
	}

	b2Array_Resize( system->remap, count );
	int* inverse = system->remap.data;
	for ( int i = 0; i < count; ++i )
	{
		inverse[permutation[i]] = i;
	}

	for ( int k = 0; k < system->pairs.count; ++k )
	{
		b2ParticlePair* pair = system->pairs.data + k;
		pair->indexA = inverse[pair->indexA];
		pair->indexB = inverse[pair->indexB];
		b2NormalizePair( pair );
	}

	for ( int k = 0; k < system->gumBonds.count; ++k )
	{
		b2ParticlePair* bond = system->gumBonds.data + k;
		bond->indexA = inverse[bond->indexA];
		bond->indexB = inverse[bond->indexB];
		b2NormalizePair( bond );
	}

	for ( int k = 0; k < system->triads.count; ++k )
	{
		b2ParticleTriad* triad = system->triads.data + k;
		triad->indexA = inverse[triad->indexA];
		triad->indexB = inverse[triad->indexB];
		triad->indexC = inverse[triad->indexC];
		b2NormalizeTriad( triad );
	}

	for ( int k = 0; k < system->pendingForces.count; ++k )
	{
		b2ParticlePendingForce* force = system->pendingForces.data + k;
		force->index = inverse[force->index];
	}

	if ( system->indexByExpirationTime != NULL )
	{
		int* order = system->indexByExpirationTime;
		for ( int k = 0; k < count; ++k )
		{
			order[k] = inverse[order[k]];
		}
	}
}

// Remap after zombie compaction, as LiquidFun SolveZombie. newIndices maps old index -> new index or
// B2_NULL_INDEX. Connections with removed particles are removed, preserving order.
void b2RemapParticlesAfterCompaction( b2ParticleSystem* system, const int* newIndices, int oldCount )
{
	int newCount = system->count;
	b2ParticleBuffers* p = &system->buffers;

	if ( p->handles != NULL )
	{
		int* handleIndices = system->handleIndices.data;
		for ( int i = 0; i < newCount; ++i )
		{
			int handle = p->handles[i];
			if ( handle != B2_NULL_INDEX )
			{
				handleIndices[handle] = i;
			}
		}
	}

	{
		int write = 0;
		for ( int k = 0; k < system->pairs.count; ++k )
		{
			b2ParticlePair pair = system->pairs.data[k];
			pair.indexA = newIndices[pair.indexA];
			pair.indexB = newIndices[pair.indexB];
			if ( pair.indexA < 0 || pair.indexB < 0 )
			{
				continue;
			}
			system->pairs.data[write++] = pair;
		}
		system->pairs.count = write;
	}

	{
		int write = 0;
		for ( int k = 0; k < system->gumBonds.count; ++k )
		{
			b2ParticlePair bond = system->gumBonds.data[k];
			bond.indexA = newIndices[bond.indexA];
			bond.indexB = newIndices[bond.indexB];
			if ( bond.indexA < 0 || bond.indexB < 0 )
			{
				continue;
			}
			system->gumBonds.data[write++] = bond;
		}
		system->gumBonds.count = write;
	}

	{
		int write = 0;
		for ( int k = 0; k < system->triads.count; ++k )
		{
			b2ParticleTriad triad = system->triads.data[k];
			triad.indexA = newIndices[triad.indexA];
			triad.indexB = newIndices[triad.indexB];
			triad.indexC = newIndices[triad.indexC];
			if ( triad.indexA < 0 || triad.indexB < 0 || triad.indexC < 0 )
			{
				continue;
			}
			system->triads.data[write++] = triad;
		}
		system->triads.count = write;
	}

	{
		int write = 0;
		for ( int k = 0; k < system->pendingForces.count; ++k )
		{
			b2ParticlePendingForce force = system->pendingForces.data[k];
			force.index = newIndices[force.index];
			if ( force.index < 0 )
			{
				continue;
			}
			system->pendingForces.data[write++] = force;
		}
		system->pendingForces.count = write;
	}

	// Update lifetime indices.
	if ( system->indexByExpirationTime != NULL )
	{
		int* order = system->indexByExpirationTime;
		int writeOffset = 0;
		for ( int readOffset = 0; readOffset < oldCount; readOffset++ )
		{
			int newIndex = newIndices[order[readOffset]];
			if ( newIndex != B2_NULL_INDEX )
			{
				order[writeOffset++] = newIndex;
			}
		}
		B2_ASSERT( writeOffset == newCount );
	}
}

// As LiquidFun UpdatePairsAndTriadsWithReactiveParticles. Serial.
void b2ParticleReactiveStage( b2ParticleSystem* system, b2ParticleStepContext* context, int stripStart, int stripEnd,
							  int workerIndex )
{
	B2_UNUSED( stripStart, stripEnd, workerIndex );

	b2ParticleConnectionFilter filter = { b2_particleConnectReactive, B2_NULL_INDEX };
	b2UpdatePairsAndTriadsInternal( context->world, system, filter, B2_NULL_INDEX, system->contacts.data,
									system->contacts.count );

	uint32_t* flags = system->buffers.flags;
	int count = system->count;
	for ( int i = 0; i < count; i++ )
	{
		flags[i] &= ~(uint32_t)b2_reactiveParticle;
	}
	system->allParticleFlags &= ~(uint32_t)b2_reactiveParticle;
}

// Forces added during the solve are applied once in the next iteration, as LiquidFun SolveForce.
// Serial.
void b2ParticlePendingForceStage( b2ParticleSystem* system, b2ParticleStepContext* context, int stripStart,
								  int stripEnd, int workerIndex )
{
	B2_UNUSED( stripStart, stripEnd, workerIndex );

	int forceCount = system->pendingForces.count;
	if ( forceCount == 0 )
	{
		return;
	}

	float velocityPerForce = context->dt * b2GetParticleInvMass( system );
	b2Vec2* velocities = system->buffers.velocities;
	for ( int k = 0; k < forceCount; ++k )
	{
		const b2ParticlePendingForce* force = system->pendingForces.data + k;
		velocities[force->index] = b2MulAdd( velocities[force->index], velocityPerForce, force->force );
	}

	b2Array_Clear( system->pendingForces );
}

// As LiquidFun SolveElastic. Serial: triads have no spatial locality.
void b2ParticleElasticStage( b2ParticleSystem* system, b2ParticleStepContext* context, int stripStart, int stripEnd,
							 int workerIndex )
{
	B2_UNUSED( stripStart, stripEnd, workerIndex );

	float dt = context->dt;
	float elasticStrength = context->inv_dt * system->def.elasticStrength;
	const b2Vec2* positions = system->buffers.positions;
	b2Vec2* velocities = system->buffers.velocities;
	int triadCount = system->triads.count;
	const b2ParticleTriad* triads = system->triads.data;

	for ( int k = 0; k < triadCount; k++ )
	{
		const b2ParticleTriad* triad = triads + k;
		if ( ( triad->flags & b2_elasticParticle ) == 0 )
		{
			continue;
		}

		int a = triad->indexA;
		int b = triad->indexB;
		int c = triad->indexC;
		b2Vec2 oa = triad->pa;
		b2Vec2 ob = triad->pb;
		b2Vec2 oc = triad->pc;
		b2Vec2 pa = positions[a];
		b2Vec2 pb = positions[b];
		b2Vec2 pc = positions[c];
		b2Vec2 va = velocities[a];
		b2Vec2 vb = velocities[b];
		b2Vec2 vc = velocities[c];
		pa = b2MulAdd( pa, dt, va );
		pb = b2MulAdd( pb, dt, vb );
		pc = b2MulAdd( pc, dt, vc );
		b2Vec2 midPoint = b2MulSV( 1.0f / 3.0f, b2Add( b2Add( pa, pb ), pc ) );
		pa = b2Sub( pa, midPoint );
		pb = b2Sub( pb, midPoint );
		pc = b2Sub( pc, midPoint );
		b2Rot r;
		r.s = b2Cross( oa, pa ) + b2Cross( ob, pb ) + b2Cross( oc, pc );
		r.c = b2Dot( oa, pa ) + b2Dot( ob, pb ) + b2Dot( oc, pc );
		float r2 = r.s * r.s + r.c * r.c;
		if ( r2 > 0.0f )
		{
			// LiquidFun uses the approximate b2InvSqrt
			float invR = 1.0f / sqrtf( r2 );
			r.s *= invR;
			r.c *= invR;
		}
		else
		{
			r = b2Rot_identity;
		}

		float strength = elasticStrength * triad->strength;
		velocities[a] = b2MulAdd( va, strength, b2Sub( b2RotateVector( r, oa ), pa ) );
		velocities[b] = b2MulAdd( vb, strength, b2Sub( b2RotateVector( r, ob ), pb ) );
		velocities[c] = b2MulAdd( vc, strength, b2Sub( b2RotateVector( r, oc ), pc ) );
	}
}

// As LiquidFun SolveSpring. Serial: pairs have no spatial locality.
void b2ParticleSpringStage( b2ParticleSystem* system, b2ParticleStepContext* context, int stripStart, int stripEnd,
							int workerIndex )
{
	B2_UNUSED( stripStart, stripEnd, workerIndex );

	float dt = context->dt;
	float springStrength = context->inv_dt * system->def.springStrength;
	const b2Vec2* positions = system->buffers.positions;
	b2Vec2* velocities = system->buffers.velocities;
	int pairCount = system->pairs.count;
	const b2ParticlePair* pairs = system->pairs.data;

	for ( int k = 0; k < pairCount; k++ )
	{
		const b2ParticlePair* pair = pairs + k;
		if ( ( pair->flags & b2_springParticle ) == 0 )
		{
			continue;
		}

		int a = pair->indexA;
		int b = pair->indexB;
		b2Vec2 va = velocities[a];
		b2Vec2 vb = velocities[b];
		b2Vec2 pa = b2MulAdd( positions[a], dt, va );
		b2Vec2 pb = b2MulAdd( positions[b], dt, vb );
		b2Vec2 d = b2Sub( pb, pa );
		float r0 = pair->distance;
		float r1 = b2Length( d );
		if ( r1 == 0.0f )
		{
			// LiquidFun divides by zero here
			continue;
		}

		float strength = springStrength * pair->strength;
		b2Vec2 f = b2MulSV( strength * ( r0 - r1 ) / r1, d );
		velocities[a] = b2Sub( va, f );
		velocities[b] = b2Add( vb, f );
	}
}

static bool b2IsRigidParticleGroup( const b2World* world, int groupIndex )
{
	return groupIndex != B2_NULL_INDEX &&
		   ( world->particleGroups.data[groupIndex].groupFlags & b2_rigidParticleGroup ) != 0;
}

// As LiquidFun GetLinearVelocity
static b2Vec2 b2GetParticleLinearVelocity( const b2World* world, const b2ParticleSystem* system, int groupIndex,
										   int particleIndex, b2Vec2 point )
{
	if ( b2IsRigidParticleGroup( world, groupIndex ) )
	{
		const b2ParticleGroup* group = world->particleGroups.data + groupIndex;
		return b2Add( group->linearVelocity, b2CrossSV( group->angularVelocity, b2Sub( point, group->center ) ) );
	}

	return system->buffers.velocities[particleIndex];
}

typedef struct b2BarrierContext
{
	b2World* world;
	b2ParticleSystem* system;
	float tmax;
	float inv_dt;
	int a, b;
	int aGroup, bGroup;
	b2Vec2 pa, va, pba, vba;
} b2BarrierContext;

// As the inner loop of LiquidFun SolveBarrier
static bool b2BarrierCallback( int c, void* userContext )
{
	b2BarrierContext* bc = userContext;
	b2World* world = bc->world;
	b2ParticleSystem* system = bc->system;
	b2Vec2 pc = system->buffers.positions[c];
	int cGroup = system->buffers.groupIndices[c];
	if ( bc->aGroup == cGroup || bc->bGroup == cGroup )
	{
		return true;
	}

	b2Vec2 pa = bc->pa;
	b2Vec2 va = bc->va;
	b2Vec2 pba = bc->pba;
	b2Vec2 vba = bc->vba;
	float tmax = bc->tmax;

	b2Vec2 vc = b2GetParticleLinearVelocity( world, system, cGroup, c, pc );

	// Solve the equation below:
	//   (1-s)*(pa+t*va)+s*(pb+t*vb) = pc+t*vc
	// which expresses that the particle c will pass a line connecting the particles a and b at the
	// time of t. if s is between 0 and 1, c will pass between a and b.
	b2Vec2 pca = b2Sub( pc, pa );
	b2Vec2 vca = b2Sub( vc, va );
	float e2 = b2Cross( vba, vca );
	float e1 = b2Cross( pba, vca ) - b2Cross( pca, vba );
	float e0 = b2Cross( pba, pca );
	float s, t;
	b2Vec2 qba, qca;
	if ( e2 == 0.0f )
	{
		if ( e1 == 0.0f )
		{
			return true;
		}
		t = -e0 / e1;
		if ( !( t >= 0.0f && t < tmax ) )
		{
			return true;
		}
		qba = b2MulAdd( pba, t, vba );
		qca = b2MulAdd( pca, t, vca );
		s = b2Dot( qba, qca ) / b2Dot( qba, qba );
		if ( !( s >= 0.0f && s <= 1.0f ) )
		{
			return true;
		}
	}
	else
	{
		float det = e1 * e1 - 4.0f * e0 * e2;
		if ( det < 0.0f )
		{
			return true;
		}
		float sqrtDet = sqrtf( det );
		float t1 = ( -e1 - sqrtDet ) / ( 2.0f * e2 );
		float t2 = ( -e1 + sqrtDet ) / ( 2.0f * e2 );
		if ( t1 > t2 )
		{
			float tt = t1;
			t1 = t2;
			t2 = tt;
		}
		t = t1;
		qba = b2MulAdd( pba, t, vba );
		qca = b2MulAdd( pca, t, vca );
		s = b2Dot( qba, qca ) / b2Dot( qba, qba );
		if ( !( t >= 0.0f && t < tmax && s >= 0.0f && s <= 1.0f ) )
		{
			t = t2;
			if ( !( t >= 0.0f && t < tmax ) )
			{
				return true;
			}
			qba = b2MulAdd( pba, t, vba );
			qca = b2MulAdd( pca, t, vca );
			s = b2Dot( qba, qca ) / b2Dot( qba, qba );
			if ( !( s >= 0.0f && s <= 1.0f ) )
			{
				return true;
			}
		}
	}

	// Apply a force to particle c so that it will have the interpolated velocity at the collision point
	// on line ab.
	b2Vec2 dv = b2Sub( b2MulAdd( va, s, vba ), vc );
	b2Vec2 f = b2MulSV( b2GetParticleMass( system ), dv );
	if ( b2IsRigidParticleGroup( world, cGroup ) )
	{
		// If c belongs to a rigid group, the force will be distributed in the group.
		b2ParticleGroup* group = world->particleGroups.data + cGroup;
		float mass = group->mass;
		float inertia = group->inertia;
		if ( mass > 0.0f )
		{
			group->linearVelocity = b2MulAdd( group->linearVelocity, 1.0f / mass, f );
		}
		if ( inertia > 0.0f )
		{
			group->angularVelocity += b2Cross( b2Sub( pc, group->center ), f ) / inertia;
		}
	}
	else
	{
		system->buffers.velocities[c] = b2Add( system->buffers.velocities[c], dv );
	}

	// Apply a reversed force to particle c after particle movement so that momentum will be preserved.
	b2Vec2 reverse = b2MulSV( -bc->inv_dt, f );
	if ( ( reverse.x != 0.0f || reverse.y != 0.0f ) && ( system->buffers.flags[c] & b2_wallParticle ) == 0 )
	{
		b2ParticlePendingForce* pending = b2Array_Emplace( system->pendingForces );
		pending->index = c;
		pending->force = reverse;
	}

	return true;
}

// As LiquidFun SolveBarrier. Serial. The candidates of each pair are found in the cells around the
// pair with the sorted keys of the current iteration.
void b2ParticleBarrierStage( b2ParticleSystem* system, b2ParticleStepContext* context, int stripStart, int stripEnd,
							 int workerIndex )
{
	B2_UNUSED( stripStart, stripEnd, workerIndex );

	b2World* world = context->world;
	int count = system->count;
	const uint32_t* flags = system->buffers.flags;
	b2Vec2* velocities = system->buffers.velocities;
	const b2Vec2* positions = system->buffers.positions;
	const int* groupIndices = system->buffers.groupIndices;

	// If a particle is passing between paired barrier particles, its velocity will be decelerated to
	// avoid passing.
	uint32_t barrierWallFlags = b2_barrierParticle | b2_wallParticle;
	for ( int i = 0; i < count; i++ )
	{
		if ( ( flags[i] & barrierWallFlags ) == barrierWallFlags )
		{
			velocities[i] = b2Vec2_zero;
		}
	}

	b2BarrierContext bc = { 0 };
	bc.world = world;
	bc.system = system;
	bc.tmax = B2_BARRIER_COLLISION_TIME * context->dt;
	bc.inv_dt = context->inv_dt;

	int pairCount = system->pairs.count;
	for ( int k = 0; k < pairCount; k++ )
	{
		const b2ParticlePair* pair = system->pairs.data + k;
		if ( ( pair->flags & b2_barrierParticle ) == 0 )
		{
			continue;
		}

		int a = pair->indexA;
		int b = pair->indexB;
		b2Vec2 pa = positions[a];
		b2Vec2 pb = positions[b];
		int aGroup = groupIndices[a];
		int bGroup = groupIndices[b];
		b2Vec2 va = b2GetParticleLinearVelocity( world, system, aGroup, a, pa );
		b2Vec2 vb = b2GetParticleLinearVelocity( world, system, bGroup, b, pb );

		bc.a = a;
		bc.b = b;
		bc.aGroup = aGroup;
		bc.bGroup = bGroup;
		bc.pa = pa;
		bc.va = va;
		bc.pba = b2Sub( pb, pa );
		bc.vba = b2Sub( vb, va );

		b2QueryParticleCellsInStep( system, a, b, b2BarrierCallback, &bc );
	}
}
