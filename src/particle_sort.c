// SPDX-FileCopyrightText: 2026 Erin Catto
// SPDX-License-Identifier: MIT

#include "arena_allocator.h"
#include "core.h"
#include "particle_system.h"
#include "physics_world.h"
#include "platform.h"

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

// Particles per block of the parallel loops of the sort, at least. Large systems use larger blocks so
// the serial radix offset computation (blocks * buckets) stays small. The sort result does not depend
// on the blocks.
#define B2_PARTICLE_SORT_BLOCK_SIZE 2048
#define B2_PARTICLE_SORT_MAX_BLOCKS 64

// Radix digits are at most this wide. The digit width is chosen per sort from the key bits in use.
#define B2_RADIX_MAX_BITS 10
#define B2_RADIX_MAX_BUCKETS ( 1 << B2_RADIX_MAX_BITS )

// Shared state of the parallel passes of the sort. Blocks are fixed index ranges of blockSize
// particles, independent of the worker count.
typedef struct b2ParticleSortContext
{
	b2ParticleSystem* system;
	int count;
	int blockSize;
	int blockCount;

	// Per block bounds, key bit reductions, sortedness and digit histograms
	b2AABB* blockBounds;
	uint32_t* blockAnd;
	uint32_t* blockOr;
	bool* blockSorted;

	// Per block digit counts, blockCount * bucketCount
	int* histograms;

	// Digits of radixBits bits, the first one counted by the key pass
	int radixBits;
	int bucketCount;
	uint32_t digitMask;

	// Radix pass
	int shift;
	const uint32_t* srcKeys;
	const int* srcIndices;
	uint32_t* dstKeys;
	int* dstIndices;
} b2ParticleSortContext;

static void b2ParticleBoundsTask( void* context, int startBlock, int endBlock, int workerIndex )
{
	B2_UNUSED( workerIndex );
	b2ParticleSortContext* sort = context;
	const b2Vec2* positions = sort->system->buffers.positions;
	int count = sort->count;

	for ( int block = startBlock; block < endBlock; ++block )
	{
		int start = block * sort->blockSize;
		int end = b2MinInt( start + sort->blockSize, count );
		// Four independent accumulators shorten the dependency chain. The combination order is fixed.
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

		lower[0] = b2Min( b2Min( lower[0], lower[1] ), b2Min( lower[2], lower[3] ) );
		upper[0] = b2Max( b2Max( upper[0], upper[1] ), b2Max( upper[2], upper[3] ) );
		sort->blockBounds[block] = (b2AABB){ lower[0], upper[0] };
	}
}

// Keys of a block plus the per block data the sort needs: bit reductions for skipping constant digits,
// sortedness, and the histogram of the first digit.
static void b2ParticleKeysTask( void* context, int startBlock, int endBlock, int workerIndex )
{
	B2_UNUSED( workerIndex );
	b2ParticleSortContext* sort = context;
	b2ParticleSystem* system = sort->system;
	const b2Vec2* positions = system->buffers.positions;
	uint32_t* keys = system->keys;
	int count = sort->count;

	int minorBits = system->minorBits;
	double inverseCellSize = system->inverseCellSize;
	double lowerMajorCell = system->lowerMajorCell;
	double lowerMinorCell = system->lowerMinorCell;
	double maxMajorCell = (double)system->maxMajor;
	double maxMinorCell = (double)system->maxMinor;
	int majorIndex = system->majorAxis;
	int minorIndex = 1 - majorIndex;

	for ( int block = startBlock; block < endBlock; ++block )
	{
		int start = block * sort->blockSize;
		int end = b2MinInt( start + sort->blockSize, count );

		// Exact cell coordinates, see the comment at the top
		for ( int i = start; i < end; ++i )
		{
			const float* p = &positions[i].x;
			double major = floor( (double)p[majorIndex] * inverseCellSize ) - lowerMajorCell;
			double minor = floor( (double)p[minorIndex] * inverseCellSize ) - lowerMinorCell;

			// The clamp also guards against non-finite positions
			major = major > 0.0 ? ( major < maxMajorCell ? major : maxMajorCell ) : 0.0;
			minor = minor > 0.0 ? ( minor < maxMinorCell ? minor : maxMinorCell ) : 0.0;

			keys[i] = ( (uint32_t)major << minorBits ) | ( (uint32_t)minor + 1u );
		}

		int* histogram = sort->histograms + block * sort->bucketCount;
		memset( histogram, 0, sort->bucketCount * sizeof( int ) );
		uint32_t digitMask = sort->digitMask;
		uint32_t keyAnd = 0xFFFFFFFFu;
		uint32_t keyOr = 0;
		bool sorted = true;
		uint32_t previous = keys[start];
		for ( int i = start; i < end; ++i )
		{
			uint32_t key = keys[i];
			keyAnd &= key;
			keyOr |= key;
			sorted = sorted && previous <= key;
			previous = key;
			histogram[key & digitMask] += 1;
		}

		sort->blockAnd[block] = keyAnd;
		sort->blockOr[block] = keyOr;
		sort->blockSorted[block] = sorted;
	}
}

static void b2ParticleHistogramTask( void* context, int startBlock, int endBlock, int workerIndex )
{
	B2_UNUSED( workerIndex );
	b2ParticleSortContext* sort = context;
	const uint32_t* keys = sort->srcKeys;
	int shift = sort->shift;
	uint32_t digitMask = sort->digitMask;
	int count = sort->count;

	for ( int block = startBlock; block < endBlock; ++block )
	{
		int start = block * sort->blockSize;
		int end = b2MinInt( start + sort->blockSize, count );
		int* histogram = sort->histograms + block * sort->bucketCount;
		memset( histogram, 0, sort->bucketCount * sizeof( int ) );

		// Higher digits of nearly sorted keys come in long runs. Counting runs in a register avoids a
		// chain of increments of the same counter through memory.
		uint32_t current = ( keys[start] >> shift ) & digitMask;
		int run = 0;
		for ( int i = start; i < end; ++i )
		{
			uint32_t digit = ( keys[i] >> shift ) & digitMask;
			if ( digit != current )
			{
				histogram[current] += run;
				current = digit;
				run = 0;
			}
			run += 1;
		}
		histogram[current] += run;
	}
}

// Stable scatter of a block. The histogram of the block holds its write offsets.
static void b2ParticleScatterTask( void* context, int startBlock, int endBlock, int workerIndex )
{
	B2_UNUSED( workerIndex );
	b2ParticleSortContext* sort = context;
	const uint32_t* srcKeys = sort->srcKeys;
	const int* srcIndices = sort->srcIndices;
	uint32_t* dstKeys = sort->dstKeys;
	int* dstIndices = sort->dstIndices;
	int shift = sort->shift;
	uint32_t digitMask = sort->digitMask;
	int count = sort->count;

	for ( int block = startBlock; block < endBlock; ++block )
	{
		int start = block * sort->blockSize;
		int end = b2MinInt( start + sort->blockSize, count );
		int* offsets = sort->histograms + block * sort->bucketCount;

		if ( srcIndices == NULL )
		{
			// First pass, the source order is the identity
			for ( int i = start; i < end; ++i )
			{
				uint32_t key = srcKeys[i];
				int dst = offsets[( key >> shift ) & digitMask]++;
				dstKeys[dst] = key;
				dstIndices[dst] = i;
			}
		}
		else
		{
			// Higher digits come in long runs, keep the write cursor of the run in a register
			uint32_t current = ( srcKeys[start] >> shift ) & digitMask;
			int dst = offsets[current];
			for ( int i = start; i < end; ++i )
			{
				uint32_t key = srcKeys[i];
				uint32_t digit = ( key >> shift ) & digitMask;
				if ( digit != current )
				{
					offsets[current] = dst;
					current = digit;
					dst = offsets[digit];
				}
				dstKeys[dst] = key;
				dstIndices[dst] = srcIndices[i];
				dst += 1;
			}
			offsets[current] = dst;
		}
	}
}

// Turn the per block histograms into write offsets: bucket major, block minor. This is what makes the
// parallel scatter stable and identical to a serial counting sort. Memory is visited block by block.
static void b2ComputeRadixOffsets( int* histograms, int blockCount, int bucketCount )
{
	int bucketStarts[B2_RADIX_MAX_BUCKETS] = { 0 };
	for ( int block = 0; block < blockCount; ++block )
	{
		const int* h = histograms + block * bucketCount;
		for ( int bucket = 0; bucket < bucketCount; ++bucket )
		{
			bucketStarts[bucket] += h[bucket];
		}
	}

	int sum = 0;
	for ( int bucket = 0; bucket < bucketCount; ++bucket )
	{
		int n = bucketStarts[bucket];
		bucketStarts[bucket] = sum;
		sum += n;
	}

	for ( int block = 0; block < blockCount; ++block )
	{
		int* h = histograms + block * bucketCount;
		for ( int bucket = 0; bucket < bucketCount; ++bucket )
		{
			int n = h[bucket];
			h[bucket] = bucketStarts[bucket];
			bucketStarts[bucket] += n;
		}
	}
}

// Choose the grid from the particle bounds. Cells are aligned to multiples of the diameter in the
// system frame. See the comment at the top. Returns the number of key bits in use.
static int b2ComputeParticleGrid( b2ParticleSystem* system, b2Vec2 lower, b2Vec2 upper )
{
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

	system->majorAxis = majorAxis;
	system->minorBits = minorBits;
	system->maxMinor = ( 1u << minorBits ) - 3u;
	system->maxMajor = (uint32_t)( ( 1ull << ( 32 - minorBits ) ) - 1ull );
	system->inverseCellSize = inverseCellSize;
	system->lowerMajorCell = majorAxis == 0 ? lowerCellX : lowerCellY;
	system->lowerMinorCell = majorAxis == 0 ? lowerCellY : lowerCellX;

	// Bits in use by the keys: the major coordinate is at most cellCount - 1, clamped. A non-finite
	// count (non-finite positions) uses all bits.
	double majorCellCount = majorAxis == 0 ? cellCountX : cellCountY;
	uint32_t maxMajor = system->maxMajor;
	if ( majorCellCount - 1.0 < (double)maxMajor )
	{
		maxMajor = majorCellCount >= 1.0 ? (uint32_t)( majorCellCount - 1.0 ) : 0u;
	}

	int majorBits = maxMajor == 0 ? 0 : 32 - (int)b2CLZ32( maxMajor );
	return minorBits + majorBits;
}

// Stable LSD radix sort of the keys, in parallel over fixed blocks. Digits that are equal for all keys
// are skipped. The histograms of the first digit come from the key pass. Returns the permutation (new
// index -> old index) in indices and writes the sorted keys back to keys.
static void b2RadixSortParticleKeys( b2World* world, b2ParticleSortContext* sort, int keyBits, uint32_t constantBits,
									 int* indices )
{
	b2ParticleSystem* system = sort->system;
	int count = sort->count;
	int blockCount = sort->blockCount;
	int radixBits = sort->radixBits;
	b2Stack* stack = &world->stack;
	uint32_t* keys = system->keys;

	uint32_t* tempKeys = b2StackAlloc( stack, count * (int)sizeof( uint32_t ), "particle sort keys" );
	int* tempIndices = b2StackAlloc( stack, count * (int)sizeof( int ), "particle sort indices" );

	uint32_t* srcKeys = keys;
	int* srcIndices = NULL;
	uint32_t* dstKeys = tempKeys;
	int* dstIndices = tempIndices;

	for ( int shift = 0; shift < keyBits; shift += radixBits )
	{
		if ( ( ( constantBits >> shift ) & sort->digitMask ) == sort->digitMask )
		{
			continue;
		}

		sort->shift = shift;
		sort->srcKeys = srcKeys;
		sort->srcIndices = srcIndices;
		sort->dstKeys = dstKeys;
		sort->dstIndices = dstIndices;

		// The key pass counted the first digit
		if ( shift > 0 )
		{
			b2ParticleParallelFor( world, b2ParticleHistogramTask, sort, blockCount, 1 );
		}

		b2ComputeRadixOffsets( sort->histograms, blockCount, sort->bucketCount );
		b2ParticleParallelFor( world, b2ParticleScatterTask, sort, blockCount, 1 );

		// The destination of this pass is the source of the next one
		uint32_t* nextKeys = dstKeys;
		int* nextIndices = dstIndices;
		dstKeys = srcKeys;
		dstIndices = srcIndices == NULL ? indices : srcIndices;
		srcKeys = nextKeys;
		srcIndices = nextIndices;
	}

	if ( srcIndices == NULL )
	{
		// Unsorted keys with all digits constant cannot happen
		B2_ASSERT( false );
		for ( int i = 0; i < count; ++i )
		{
			indices[i] = i;
		}
	}
	else if ( srcIndices != indices )
	{
		memcpy( indices, srcIndices, count * sizeof( int ) );
	}

	if ( srcKeys != keys )
	{
		memcpy( keys, srcKeys, count * sizeof( uint32_t ) );
	}

	b2StackFree( stack, tempIndices );
	b2StackFree( stack, tempKeys );
}

typedef struct b2ParticleGatherContext
{
	void* dst;
	const void* src;
	const int* permutation;
	int count;
	int elementSize;
} b2ParticleGatherContext;

static void b2ParticleGatherTask( void* context, int startBlock, int endBlock, int workerIndex )
{
	B2_UNUSED( workerIndex );
	const b2ParticleGatherContext* gather = context;
	const int* permutation = gather->permutation;
	int start = startBlock * B2_PARTICLE_SORT_BLOCK_SIZE;
	int end = b2MinInt( endBlock * B2_PARTICLE_SORT_BLOCK_SIZE, gather->count );

	switch ( gather->elementSize )
	{
		case 4:
		{
			uint32_t* dst = gather->dst;
			const uint32_t* src = gather->src;
			for ( int i = start; i < end; ++i )
			{
				dst[i] = src[permutation[i]];
			}
		}
		break;

		case 8:
		{
			uint64_t* dst = gather->dst;
			const uint64_t* src = gather->src;
			for ( int i = start; i < end; ++i )
			{
				dst[i] = src[permutation[i]];
			}
		}
		break;

		default:
		{
			char* dst = gather->dst;
			const char* src = gather->src;
			size_t size = (size_t)gather->elementSize;
			for ( int i = start; i < end; ++i )
			{
				memcpy( dst + i * size, src + permutation[i] * size, size );
			}
		}
		break;
	}
}

// dst[i] = src[permutation[i]], in parallel when called from the particle step
static void b2GatherParticleBuffer( b2ParticleSystem* system, void* dst, const void* src, const int* permutation, int count,
									int elementSize )
{
	b2ParticleGatherContext gather = { dst, src, permutation, count, elementSize };
	int blockCount = ( count + B2_PARTICLE_SORT_BLOCK_SIZE - 1 ) / B2_PARTICLE_SORT_BLOCK_SIZE;
	b2ParticleParallelFor( b2GetWorld( system->worldId ), b2ParticleGatherTask, &gather, blockCount, 1 );
}

#define B2_GATHER( FIELD, TYPE )                                                                                       \
	do                                                                                                                 \
	{                                                                                                                  \
		TYPE* src = system->buffers.FIELD;                                                                             \
		TYPE* dst = system->back.FIELD;                                                                                \
		b2GatherParticleBuffer( system, dst, src, permutation, count, (int)sizeof( TYPE ) );                           \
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

	b2Stack* stack = &world->stack;
	int blockSize = b2MaxInt( B2_PARTICLE_SORT_BLOCK_SIZE, ( count + B2_PARTICLE_SORT_MAX_BLOCKS - 1 ) / B2_PARTICLE_SORT_MAX_BLOCKS );
	int blockCount = ( count + blockSize - 1 ) / blockSize;

	b2ParticleSortContext sort = { 0 };
	sort.system = system;
	sort.count = count;
	sort.blockSize = blockSize;
	sort.blockCount = blockCount;
	sort.blockBounds = b2StackAlloc( stack, blockCount * (int)sizeof( b2AABB ), "particle block bounds" );
	sort.blockAnd = b2StackAlloc( stack, blockCount * (int)sizeof( uint32_t ), "particle block and" );
	sort.blockOr = b2StackAlloc( stack, blockCount * (int)sizeof( uint32_t ), "particle block or" );
	sort.blockSorted = b2StackAlloc( stack, blockCount * (int)sizeof( bool ), "particle block sorted" );
	sort.histograms = b2StackAlloc( stack, blockCount * B2_RADIX_MAX_BUCKETS * (int)sizeof( int ), "particle histograms" );

	b2ParticleProfileBegin( keyTicks );

	// Bounds, reduced in block order. Min and max are exact, so any order gives the same result.
	b2ParticleParallelFor( world, b2ParticleBoundsTask, &sort, blockCount, 1 );
	b2Vec2 lower = sort.blockBounds[0].lowerBound;
	b2Vec2 upper = sort.blockBounds[0].upperBound;
	for ( int block = 1; block < blockCount; ++block )
	{
		lower = b2Min( lower, sort.blockBounds[block].lowerBound );
		upper = b2Max( upper, sort.blockBounds[block].upperBound );
	}

	// Fewest passes of at most B2_RADIX_MAX_BITS bits over the key bits in use
	int keyBits = b2ComputeParticleGrid( system, lower, upper );
	int passCount = b2MaxInt( 1, ( keyBits + B2_RADIX_MAX_BITS - 1 ) / B2_RADIX_MAX_BITS );
	sort.radixBits = ( keyBits + passCount - 1 ) / passCount;
	sort.radixBits = b2MaxInt( 1, sort.radixBits );
	sort.bucketCount = 1 << sort.radixBits;
	sort.digitMask = (uint32_t)sort.bucketCount - 1u;

	b2ParticleParallelFor( world, b2ParticleKeysTask, &sort, blockCount, 1 );

	// Skip the sort if the keys are already in order
	const uint32_t* keys = system->keys;
	bool sorted = true;
	uint32_t keyAnd = 0xFFFFFFFFu;
	uint32_t keyOr = 0;
	for ( int block = 0; block < blockCount; ++block )
	{
		int start = block * blockSize;
		sorted = sorted && sort.blockSorted[block] && ( block == 0 || keys[start - 1] <= keys[start] );
		keyAnd &= sort.blockAnd[block];
		keyOr |= sort.blockOr[block];
	}

	b2ParticleProfileEnd( "sort: keys", keyTicks );

	if ( sorted == false )
	{
		b2ParticleProfileBegin( radixTicks );
		int* permutation = b2StackAlloc( stack, count * (int)sizeof( int ), "particle permutation" );

		// Bits that are the same in all keys
		B2_ASSERT( keyBits == 32 || ( keyOr >> keyBits ) == 0 );
		uint32_t constantBits = keyAnd | ~keyOr;
		b2RadixSortParticleKeys( world, &sort, keyBits, constantBits, permutation );
		b2ParticleProfileEnd( "sort: radix", radixTicks );

		b2ParticleProfileBegin( gatherTicks );
		b2GatherParticles( system, permutation );
		b2StackFree( stack, permutation );
		b2ParticleProfileEnd( "sort: gather", gatherTicks );
	}

	b2StackFree( stack, sort.histograms );
	b2StackFree( stack, sort.blockSorted );
	b2StackFree( stack, sort.blockOr );
	b2StackFree( stack, sort.blockAnd );
	b2StackFree( stack, sort.blockBounds );

	b2ParticleProfileBegin( stripTicks );
	b2BuildParticleStrips( system );
	b2ParticleProfileEnd( "sort: strips", stripTicks );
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
