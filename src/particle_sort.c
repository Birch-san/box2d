// SPDX-FileCopyrightText: 2026 Erin Catto
// SPDX-License-Identifier: MIT

#include "arena_allocator.h"
#include "core.h"
#include "particle_system.h"
#include "physics_world.h"

#include "box2d/math_functions.h"

#include <math.h>
#include <string.h>

// Spatial sort, see docs/particles_design.md section 4.
//
// The grid cell size is the particle diameter and cells are aligned to multiples of the diameter in
// the system frame. The major axis is the axis with more cells, which maximises the number of rows.
// key = major << minorBits | (minor + 1). The minor coordinate is offset by one so that the
// neighbour cells minor - 1 and minor + 1 have valid keys. Coordinates are clamped to the key range.
// Clamping is monotone so it only merges cells, which may add candidates but never loses contacts.
//
// The cell coordinates are computed in double. Two particles closer than the diameter then always
// have cell coordinates that differ by at most one, regardless of rounding.

static void b2ComputeParticleKeys( b2ParticleSystem* system )
{
	int count = system->count;
	const b2Vec2* positions = system->buffers.positions;
	uint32_t* keys = system->keys;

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

	// Smallest minorBits that holds minor + 2 for every minor cell, at most 30 bits
	int minorBits = 2;
	while ( minorBits < 30 && (double)( 1u << minorBits ) < minorCellCount + 2.0 )
	{
		minorBits += 1;
	}

	uint32_t maxMinor = ( 1u << minorBits ) - 3u;
	uint32_t maxMajor = (uint32_t)( ( 1ull << ( 32 - minorBits ) ) - 1ull );

	system->majorAxis = majorAxis;
	system->minorBits = minorBits;
	system->maxMajor = maxMajor;

	double lowerMajorCell = majorAxis == 0 ? lowerCellX : lowerCellY;
	double lowerMinorCell = majorAxis == 0 ? lowerCellY : lowerCellX;
	double maxMajorCell = (double)maxMajor;
	double maxMinorCell = (double)maxMinor;

	for ( int i = 0; i < count; ++i )
	{
		b2Vec2 p = positions[i];
		double majorCoordinate = majorAxis == 0 ? (double)p.x : (double)p.y;
		double minorCoordinate = majorAxis == 0 ? (double)p.y : (double)p.x;
		double major = floor( majorCoordinate * inverseCellSize ) - lowerMajorCell;
		double minor = floor( minorCoordinate * inverseCellSize ) - lowerMinorCell;

		// The clamp also guards against non-finite positions
		major = major > 0.0 ? ( major < maxMajorCell ? major : maxMajorCell ) : 0.0;
		minor = minor > 0.0 ? ( minor < maxMinorCell ? minor : maxMinorCell ) : 0.0;

		keys[i] = ( (uint32_t)major << minorBits ) | ( (uint32_t)minor + 1u );
	}
}

// Stable LSD radix sort of (key, index) pairs with 8 bit digits. Digits that are equal for all keys
// are skipped. Returns the permutation (new index -> old index) in indices. The sorted keys are
// written back to keys.
static void b2RadixSortParticleKeys( b2Stack* stack, uint32_t* keys, int* indices, int count )
{
	uint32_t* tempKeys = b2StackAlloc( stack, count * (int)sizeof( uint32_t ), "particle sort keys" );
	int* tempIndices = b2StackAlloc( stack, count * (int)sizeof( int ), "particle sort indices" );

	int histograms[4][256];
	memset( histograms, 0, sizeof( histograms ) );

	for ( int i = 0; i < count; ++i )
	{
		uint32_t key = keys[i];
		histograms[0][key & 0xFF] += 1;
		histograms[1][( key >> 8 ) & 0xFF] += 1;
		histograms[2][( key >> 16 ) & 0xFF] += 1;
		histograms[3][key >> 24] += 1;
		indices[i] = i;
	}

	uint32_t* srcKeys = keys;
	int* srcIndices = indices;
	uint32_t* dstKeys = tempKeys;
	int* dstIndices = tempIndices;

	for ( int digit = 0; digit < 4; ++digit )
	{
		int shift = 8 * digit;
		int* histogram = histograms[digit];

		// Skip constant digits
		if ( histogram[( srcKeys[0] >> shift ) & 0xFF] == count )
		{
			continue;
		}

		int offsets[256];
		int sum = 0;
		for ( int b = 0; b < 256; ++b )
		{
			offsets[b] = sum;
			sum += histogram[b];
		}

		for ( int i = 0; i < count; ++i )
		{
			uint32_t key = srcKeys[i];
			int bucket = ( key >> shift ) & 0xFF;
			int dst = offsets[bucket]++;
			dstKeys[dst] = key;
			dstIndices[dst] = srcIndices[i];
		}

		B2_SWAP( srcKeys, dstKeys );
		B2_SWAP( srcIndices, dstIndices );
	}

	if ( srcKeys != keys )
	{
		memcpy( keys, srcKeys, count * sizeof( uint32_t ) );
		memcpy( indices, srcIndices, count * sizeof( int ) );
	}

	b2StackFree( stack, tempIndices );
	b2StackFree( stack, tempKeys );
}

#define B2_GATHER( FIELD, TYPE )                                                                                       \
	do                                                                                                                 \
	{                                                                                                                  \
		TYPE* src = system->buffers.FIELD;                                                                             \
		TYPE* dst = system->back.FIELD;                                                                                \
		for ( int i = 0; i < count; ++i )                                                                              \
		{                                                                                                              \
			dst[i] = src[permutation[i]];                                                                              \
		}                                                                                                              \
		system->back.FIELD = src;                                                                                      \
		system->buffers.FIELD = dst;                                                                                   \
	}                                                                                                                  \
	while ( 0 )

// Gather the persistent buffers through the permutation into the back buffers and swap.
static void b2GatherParticles( b2ParticleSystem* system, const int* permutation )
{
	int count = system->count;
	B2_GATHER( positions, b2Vec2 );
	B2_GATHER( velocities, b2Vec2 );
	B2_GATHER( flags, uint32_t );
	B2_GATHER( groupIndices, int );

	// Forces are all zero unless a force was applied
	if ( system->hasForce )
	{
		B2_GATHER( forces, b2Vec2 );
	}

	if ( system->buffers.colors != NULL )
	{
		B2_GATHER( colors, b2ParticleColor );
	}

	if ( system->buffers.userData != NULL )
	{
		B2_GATHER( userData, void* );
	}

	// Lazily allocated buffers
	if ( system->buffers.staticPressures != NULL )
	{
		B2_GATHER( staticPressures, float );
	}

	if ( system->buffers.depths != NULL )
	{
		B2_GATHER( depths, float );
	}

	if ( system->buffers.expirationTimes != NULL )
	{
		B2_GATHER( expirationTimes, int );
	}

	if ( system->buffers.handles != NULL )
	{
		B2_GATHER( handles, int );
	}

	// Pairs, triads, handles, pending forces and the expiration time order are remapped here
	b2RemapParticlesAfterSort( system, permutation );
}

#undef B2_GATHER

static void b2BuildParticleStrips( b2ParticleSystem* system )
{
	int count = system->count;
	const uint32_t* keys = system->keys;
	int minorBits = system->minorBits;

	b2Array_Clear( system->rowStarts );
	b2Array_Push( system->rowStarts, 0 );
	uint32_t row = keys[0] >> minorBits;
	for ( int i = 1; i < count; ++i )
	{
		uint32_t nextRow = keys[i] >> minorBits;
		if ( nextRow != row )
		{
			b2Array_Push( system->rowStarts, i );
			row = nextRow;
		}
	}

	// sentinel
	b2Array_Push( system->rowStarts, count );

	// Group whole rows into strips of at least B2_PARTICLE_STRIP_TARGET particles
	b2Array_Clear( system->strips );
	int rowCount = system->rowStarts.count - 1;
	int stripStart = 0;
	for ( int r = 0; r < rowCount; ++r )
	{
		int rowEnd = system->rowStarts.data[r + 1];
		if ( rowEnd - stripStart >= B2_PARTICLE_STRIP_TARGET || r == rowCount - 1 )
		{
			b2ParticleStrip strip = { 0 };
			strip.start = stripStart;
			strip.end = rowEnd;
			b2Array_Push( system->strips, strip );
			stripStart = rowEnd;
		}
	}

	// Per strip output arrays are kept across steps
	int stripCount = system->strips.count;
	int oldCount = system->stripOutputs.count;
	if ( oldCount < stripCount )
	{
		b2Array_Reserve( system->stripOutputs, stripCount );
		memset( system->stripOutputs.data + oldCount, 0, ( stripCount - oldCount ) * sizeof( b2ParticleStripOutput ) );
		system->stripOutputs.count = stripCount;
	}
}

void b2SortParticles( b2World* world, b2ParticleSystem* system )
{
	int count = system->count;
	if ( count == 0 )
	{
		b2Array_Clear( system->rowStarts );
		b2Array_Clear( system->strips );
		return;
	}

	b2ComputeParticleKeys( system );

	// Skip the sort if the keys are already in order
	const uint32_t* keys = system->keys;
	bool sorted = true;
	for ( int i = 1; i < count; ++i )
	{
		if ( keys[i] < keys[i - 1] )
		{
			sorted = false;
			break;
		}
	}

	if ( sorted == false )
	{
		int* permutation = b2StackAlloc( &world->stack, count * (int)sizeof( int ), "particle permutation" );
		b2RadixSortParticleKeys( &world->stack, system->keys, permutation, count );
		b2GatherParticles( system, permutation );
		b2StackFree( &world->stack, permutation );
	}

	b2BuildParticleStrips( system );
}

// Check the layout invariants: keys are sorted, strips hold whole rows and cover all particles,
// and each contact (a, b) has a < b with b in the same row as a or in the next row, so b is in the
// strip of a or the next strip.
bool b2ValidateParticleLayout( const b2ParticleSystem* system )
{
	int count = system->count;
	const uint32_t* keys = system->keys;
	int minorBits = system->minorBits;

	for ( int i = 1; i < count; ++i )
	{
		if ( keys[i] < keys[i - 1] )
		{
			return false;
		}
	}

	int stripCount = system->strips.count;
	int next = 0;
	for ( int s = 0; s < stripCount; ++s )
	{
		const b2ParticleStrip* strip = system->strips.data + s;
		if ( strip->start != next || strip->end <= strip->start )
		{
			return false;
		}

		// A strip never splits a row
		if ( strip->start > 0 && ( keys[strip->start] >> minorBits ) == ( keys[strip->start - 1] >> minorBits ) )
		{
			return false;
		}

		next = strip->end;
	}

	if ( next != count && !( count == 0 && stripCount == 0 ) )
	{
		return false;
	}

	for ( int s = 0; s < stripCount; ++s )
	{
		const b2ParticleStrip* strip = system->strips.data + s;
		int nextStripEnd = s + 1 < stripCount ? system->strips.data[s + 1].end : strip->end;
		for ( int k = strip->contactStart; k < strip->contactEnd; ++k )
		{
			const b2ParticleContact* contact = system->contacts.data + k;
			int a = contact->indexA;
			int b = contact->indexB;
			if ( a < strip->start || strip->end <= a || b <= a || nextStripEnd <= b )
			{
				return false;
			}

			uint32_t rowA = keys[a] >> minorBits;
			uint32_t rowB = keys[b] >> minorBits;
			if ( rowB != rowA && rowB != rowA + 1 )
			{
				return false;
			}
		}

		for ( int k = strip->bodyContactStart; k < strip->bodyContactEnd; ++k )
		{
			int a = system->bodyContacts.data[k].particleIndex;
			if ( a < strip->start || strip->end <= a )
			{
				return false;
			}
		}
	}

	return true;
}
