// SPDX-FileCopyrightText: 2026 Erin Catto
// SPDX-License-Identifier: MIT

// Particle simulation (LiquidFun for Box2D v3). See docs/particles_design.md.
//
// Particles are stored as structure-of-arrays and physically re-sorted in grid order every
// iteration. Sorted particles are partitioned into strips of whole grid rows. A contact (a, b) with
// a < b has b in the same row as a or in the next row, so a contact owned by strip s only touches
// particles of strips s and s + 1. Even strips are processed concurrently, then odd strips, without
// locks. The partition depends only on the particle layout, never on the worker count, which keeps
// the simulation deterministic across worker counts.

#pragma once

#include "container.h"
#include "core.h"
#include "id_pool.h"

#include "box2d/constants.h"
#include "box2d/particle.h"
#include "box2d/types.h"

typedef struct b2BodyState b2BodyState;
typedef struct b2Shape b2Shape;
typedef struct b2World b2World;

// Minimum number of particles per strip. Strips hold whole grid rows. The strip partition sets the
// order of the colored stages, so changing it changes results (deterministically). 256 is 5 to 7%
// faster than 1024 at 4 and 8 workers on the dam benchmarks.
#ifndef B2_PARTICLE_STRIP_TARGET
#define B2_PARTICLE_STRIP_TARGET 256
#endif

// LiquidFun tuning constants (b2_common.h)
#define B2_PARTICLE_STRIDE 0.75f
#define B2_MIN_PARTICLE_WEIGHT 1.0f
#define B2_MAX_PARTICLE_PRESSURE 0.25f
#define B2_MAX_PARTICLE_FORCE 0.5f
#define B2_MIN_PARTICLE_BUFFER_CAPACITY 256
#define B2_MAX_TRIAD_DISTANCE_SQUARED 4.0f
#define B2_BARRIER_COLLISION_TIME 2.5f

// Gum bonds: the most bonds per particle, and the range of rest lengths in particle diameters
#define B2_PARTICLE_GUM_MAX_BONDS 16
#define B2_PARTICLE_GUM_MIN_REST 0.5f
#define B2_PARTICLE_GUM_MAX_REST 1.5f
#define B2_PARTICLE_GUM_MAX_BOND_DISTANCE 1.5f

// Strain of a gum bond below which it is elastic. Plastic creep only acts on the strain beyond it, so a
// resting blob keeps its shape.
#define B2_PARTICLE_GUM_YIELD 0.1f

// Static pressure iterations that run as parallel stages. Further iterations run serially.
#define B2_PARTICLE_PARALLEL_STATIC_PRESSURE_ITERATIONS 8

// Internal group flags, values match LiquidFun
enum b2ParticleGroupInternalFlags
{
	b2_particleGroupWillBeDestroyed = 1 << 3,
	b2_particleGroupNeedsUpdateDepth = 1 << 4,

	// Not LiquidFun: keeps a group alive while particles are created for it
	b2_particleGroupBeingCreated = 1 << 5,

	b2_particleGroupInternalMask =
		b2_particleGroupWillBeDestroyed | b2_particleGroupNeedsUpdateDepth | b2_particleGroupBeingCreated,
};

// Particle flag sets, as LiquidFun
#define B2_PARTICLE_PAIR_FLAGS ( b2_springParticle | b2_barrierParticle )
#define B2_PARTICLE_TRIAD_FLAGS ( b2_elasticParticle )
#define B2_PARTICLE_NO_PRESSURE_FLAGS ( b2_powderParticle | b2_tensileParticle )
#define B2_PARTICLE_EXTRA_DAMPING_FLAGS ( b2_staticPressureParticle )

// A strip is a range of sorted particles made of whole grid rows.
typedef struct b2ParticleStrip
{
	int start, end;
	int contactStart, contactEnd;
	int bodyContactStart, bodyContactEnd;
} b2ParticleStrip;

// A shape that may interact with the particles of a strip, with the body kinematics needed by the
// particle stages. Coordinates are relative to the system origin.
typedef struct b2ParticleShapeCandidate
{
	int shapeId;
	int bodyId;
	b2Transform transform;
	b2AABB box;
	b2Vec2 center;
	b2Vec2 linearVelocity;
	float angularVelocity;
	float invMass;
	float invInertia;
} b2ParticleShapeCandidate;

// Deferred impulse on a body. The point is relative to the system origin.
typedef struct b2ParticleBodyImpulse
{
	int bodyId;
	b2Vec2 point;
	b2Vec2 impulse;
} b2ParticleBodyImpulse;

// A body touched by particles in the current iteration. The state pointer is refreshed after bodies
// are woken and is NULL for bodies that are not in the awake set.
typedef struct b2ParticleBodyRef
{
	int bodyId;
	b2BodyState* state;
	b2Vec2 center;
	float invMass;
	float invInertia;
	bool isDynamic;
} b2ParticleBodyRef;

b2DeclareArray( b2Vec2 );
b2DeclareArray( b2ParticleContact );
b2DeclareArray( b2ParticleBodyContact );
b2DeclareArray( b2ParticleStrip );
b2DeclareArray( b2ParticleShapeCandidate );
b2DeclareArray( b2ParticleBodyImpulse );
b2DeclareArray( b2ParticleBodyRef );
b2DeclareArray( b2ParticlePair );
b2DeclareArray( b2ParticleTriad );

// A force on a particle that is applied once at the force stage of the next iteration, as a force
// added by LiquidFun ParticleApplyForce during the solve.
typedef struct b2ParticlePendingForce
{
	int index;
	b2Vec2 force;
} b2ParticlePendingForce;

b2DeclareArray( b2ParticlePendingForce );

// Per strip output arrays, owned by the system and reused across steps because the arena allocator
// is not thread safe. Only the task processing the strip writes to them.
typedef struct b2ParticleStripOutput
{
	b2Array( b2ParticleContact ) contacts;
	b2Array( b2ParticleBodyContact ) bodyContacts;
	b2Array( int ) bodyContactBodies;
	b2Array( b2ParticleShapeCandidate ) candidates;
	b2Array( b2ParticleBodyImpulse ) impulses;
} b2ParticleStripOutput;

b2DeclareArray( b2ParticleStripOutput );

// Persistent per particle buffers. These are permuted by the spatial sort.
typedef struct b2ParticleBuffers
{
	b2Vec2* positions;
	b2Vec2* velocities;
	b2Vec2* forces;
	uint32_t* flags;
	int* groupIndices;

	// lazily allocated
	b2ParticleColor* colors;
	void** userData;

	// lazily allocated, as LiquidFun
	float* staticPressures;
	float* depths;
	int* expirationTimes;

	// Handle of each particle or B2_NULL_INDEX, lazily allocated
	int* handles;
} b2ParticleBuffers;

typedef struct b2ParticleSystem
{
	// Index in world->particleSystems, B2_NULL_INDEX when free
	int id;
	uint16_t generation;
	uint16_t worldId;

	b2Pos origin;

	// Tuning values
	b2ParticleSystemDef def;
	float diameter;
	float squaredDiameter;
	float inverseDiameter;
	float inverseDensity;
	bool paused;

	int count;
	int capacity;

	// Front buffers
	b2ParticleBuffers buffers;

	// Back buffers, gather target of the sort
	b2ParticleBuffers back;

	// Transient buffers, rebuilt each iteration
	uint32_t* keys;
	float* weights;
	float* accumulations;

	// Union of particle flags and group flags
	uint32_t allParticleFlags;
	uint32_t allGroupFlags;
	bool needsUpdateAllParticleFlags;
	bool needsUpdateAllGroupFlags;
	bool hasForce;

	// Spatial grid of the current iteration. key = major << minorBits | (minor + 1)
	int majorAxis;
	int minorBits;
	uint32_t maxMajor;
	uint32_t maxMinor;
	double inverseCellSize;
	double lowerMajorCell;
	double lowerMinorCell;

	// Start index of each non-empty row plus a sentinel
	b2Array( int ) rowStarts;
	b2Array( b2ParticleStrip ) strips;
	b2Array( b2ParticleStripOutput ) stripOutputs;

	// Merged contacts of the current iteration
	b2Array( b2ParticleContact ) contacts;
	b2Array( b2ParticleBodyContact ) bodyContacts;

	// Parallel to bodyContacts: index into bodyRefs and deferred impulse
	b2Array( int ) bodyContactRefs;
	b2Array( b2Vec2 ) bodyContactImpulses;

	// Bodies touched by body contacts, and a map from body id to body ref (B2_NULL_INDEX if none)
	b2Array( b2ParticleBodyRef ) bodyRefs;
	b2Array( int ) bodyRefMap;

	// Groups of this system: indices into world->particleGroups
	b2Array( int ) groupIds;

	// Transient buffers of M2 passes, lazily allocated with the system capacity
	b2Vec2* accumulations2;
	float* staticPressureScratch;

	// Pairs and triads, remapped when particles are re-sorted or removed
	b2Array( b2ParticlePair ) pairs;
	b2Array( b2ParticleTriad ) triads;

	// Gum bonds (pairs whose distance is the rest length), remapped like the pairs. Separate from the
	// pairs so spring and barrier pairs keep LiquidFun semantics and the gum stages only see gum.
	b2Array( b2ParticlePair ) gumBonds;

	// Forces from the barrier, applied in the next iteration
	b2Array( b2ParticlePendingForce ) pendingForces;

	// Lifetimes, as LiquidFun. indexByExpirationTime has capacity entries and holds count particle
	// indices sorted by expiration time when expirationTimesRequireSorting is false.
	int* indexByExpirationTime;
	int64_t timeElapsed;
	bool expirationTimesRequireSorting;

	// Handle table: particle index of each handle or B2_NULL_INDEX
	b2Array( int ) handleIndices;
	b2IdPool handlePool;

	// Scratch for index remapping
	b2Array( int ) remap;

	// Query index for queries outside the step, valid while queryStamp == stamp
	uint32_t* queryKeys;
	int* queryOrder;
	int queryCapacity;
	int queryStamp;
	int queryCount;
	double queryLowerX, queryLowerY;
	int queryMinorBits;
	uint32_t queryMaxMajor;
	int queryMajorAxis;

	// Incremented when particle state changes, used to cache group aggregates
	int stamp;

	void* userData;
} b2ParticleSystem;

typedef struct b2ParticleGroup
{
	// Index in world->particleGroups, B2_NULL_INDEX when free
	int id;
	uint16_t generation;
	int systemId;

	// Index in system->groupIds
	int localIndex;

	uint32_t groupFlags;
	float strength;
	void* userData;
	b2Transform transform;

	int count;

	// Rigid group velocity transform of the current iteration, as LiquidFun SolveRigid
	b2Transform velocityTransform;

	// Cached aggregates, valid when stamp == system->stamp
	int stamp;
	float mass;
	float inertia;
	b2Vec2 center;
	b2Vec2 linearVelocity;
	float angularVelocity;
} b2ParticleGroup;

b2DeclareArray( b2ParticleSystem );
b2DeclareArray( b2ParticleGroup );

typedef struct b2ParticleStepContext b2ParticleStepContext;

// A particle stage processes the strips [stripStart, stripEnd). Serial stages get all strips.
typedef void b2ParticleStageFcn( b2ParticleSystem* system, b2ParticleStepContext* context, int stripStart, int stripEnd,
								 int workerIndex );

// A parallel loop over [start, end) used by serial stages, see b2ParticleParallelFor
typedef void b2ParticleRangeFcn( void* context, int start, int end, int workerIndex );

// Strips per claimed block for per strip and colored stages. Does not change results.
#ifndef B2_PARTICLE_STRIPS_PER_BLOCK
#define B2_PARTICLE_STRIPS_PER_BLOCK 1
#endif

// A system with fewer particles than this per task uses fewer tasks. Independent of the strip target
// so small systems do not keep several tasks spinning. Does not change results.
#ifndef B2_PARTICLE_PARTICLES_PER_TASK
#define B2_PARTICLE_PARTICLES_PER_TASK 1024
#endif

// Parallel loops (b2ParticleParallelFor) per iteration budgeted in the slot array. An iteration runs at
// most 21: bounds, keys, up to 4 scatter and 3 histogram passes of the radix sort, 11 buffer gathers
// and the contact merge.
#define B2_PARTICLE_RANGE_SLOTS_PER_ITERATION 32

// Upper bound of the blocks of a parallel loop
#define B2_PARTICLE_MAX_RANGE_BLOCKS 256

typedef enum b2ParticleSlotKind
{
	b2_particleSlotStrips,
	b2_particleSlotColored,
	b2_particleSlotRange,
} b2ParticleSlotKind;

// A published unit of parallel work: one per strip stage, one per colour of a colored stage, or one
// parallel loop. A slot is written once by the orchestrator before it is published and is never
// reused within a batch, so late workers always read the descriptor they claimed against.
typedef struct b2ParticleStageSlot
{
	b2ParticleStageFcn* stageFcn;
	b2ParticleRangeFcn* rangeFcn;
	void* rangeContext;
	b2ParticleSlotKind kind;
	int color;

	// Strips, strips of the colour, or loop items
	int itemCount;
	int blockSize;
	int blockCount;

	char padding1[64 - 3 * sizeof( void* ) - 5 * sizeof( int )];
	b2AtomicInt completionCount;
	char padding2[64 - sizeof( b2AtomicInt )];
} b2ParticleStageSlot;

// The velocity of a body before the particle phase of the current world step changed it
typedef struct b2ParticleBodySnapshot
{
	int bodyId;
	b2Vec2 linearVelocity;
	float angularVelocity;
} b2ParticleBodySnapshot;

b2DeclareArray( b2ParticleBodySnapshot );

typedef struct b2ParticleWorker
{
	b2ParticleStepContext* context;
	int workerIndex;
} b2ParticleWorker;

// Cursor of the particle step and shared state of the persistent worker batch, see particle_step.c
typedef struct b2ParticleStepContext
{
	b2World* world;
	b2ParticleSystem* system;
	int systemIndex;
	int iteration;
	int stageIndex;
	int color;

	// Sub-step of the current system
	float dt;
	float inv_dt;

	// Tasks added by the particle phase in this step, for budget checks
	int stepTaskCount;

	// Parallel slots of this step that ran inline on the orchestrator because the slot array of the
	// batch was exhausted (correct and deterministic, but serial). Tests expect 0. Also the most slots
	// a batch of this step published.
	int stepInlineSlotCount;
	int stepMaxSlotCount;

	// Velocities of the bodies that particle stages pushed in this world step, before the first push,
	// and a map from body id to snapshot (B2_NULL_INDEX if none). World level, so a system also sees
	// the pushes of systems solved before it. Written only by serial stages, read by the candidate
	// queries of per strip stages. See b2RecordParticleBodyVelocity.
	b2Array( b2ParticleBodySnapshot ) bodySnapshots;
	b2Array( int ) bodySnapshotMap;

	// Upper bound of the distance a point of an awake body travels during this world step. Collision
	// queries grow their box by it in the trees of moving bodies, so a body moving into a strip is found.
	float movingBodyMargin;

	// Tasks of the batch of the current system and the index of the orchestrating task
	int taskCount;
	int orchestratorIndex;
	bool orchestrating;
	b2ParticleWorker workers[B2_MAX_WORKERS];

	// Published slots of the batch, slot i has sequence i + 1
	b2ParticleStageSlot* slots;
	int slotCount;
	int slotCapacity;

	// Per block claim stamps, the sequence of the slot that claimed the block last
	b2AtomicInt* blockStamps;
	int blockStampCapacity;

	char padding1[64];

	// The first task to arrive claims the orchestrator role
	b2AtomicInt orchestratorClaimed;
	char padding2[64];

	// Sequence of the latest published slot, 0 before the first and B2_PARTICLE_DONE_SEQUENCE at the end
	b2AtomicInt stageSequence;
	char padding3[64];
} b2ParticleStepContext;

// particle_system.c
void b2CreateParticleWorld( b2World* world );
void b2DestroyParticleWorld( b2World* world );
b2ParticleSystem* b2GetParticleSystemFromId( b2ParticleSystemId systemId );
int b2GetTotalParticleCount( b2World* world );
void b2DrawParticleSystems( b2World* world, b2DebugDraw* draw );
void b2SetParticleFlagsInternal( b2ParticleSystem* system, int index, uint32_t newFlags );
void b2SetGroupFlagsInternal( b2ParticleSystem* system, b2ParticleGroup* group, uint32_t newFlags );
int b2CreateParticleInternal( b2World* world, b2ParticleSystem* system, const b2ParticleDef* def, int groupIndex );
void b2RemoveZombieParticles( b2World* world, b2ParticleSystem* system );
void b2UpdateAllParticleFlags( b2ParticleSystem* system );
void b2UpdateAllGroupFlags( b2World* world, b2ParticleSystem* system );
float b2GetParticleStride( const b2ParticleSystem* system );
float b2GetParticleMass( const b2ParticleSystem* system );
float b2GetParticleInvMass( const b2ParticleSystem* system );

// particle_group.c
void b2DestroyParticleGroupInternal( b2World* world, b2ParticleSystem* system, b2ParticleGroup* group );
b2ParticleGroup* b2GetParticleGroupFromId( b2ParticleGroupId groupId );

// particle_sort.c
void b2SortParticles( b2World* world, b2ParticleSystem* system );
bool b2ValidateParticleLayout( const b2ParticleSystem* system );

// particle_contact.c
int b2ParticleContactRun( const b2Vec2* positions, const uint32_t* flags, int a, int runStart, int runEnd,
						  float diameter, b2ParticleContact* out );
void b2ParticleShapeDistance( const b2Shape* shape, b2Transform transform, b2Vec2 point, float* distance,
							  b2Vec2* normal );
void b2QueryParticleCandidates( b2World* world, b2ParticleSystem* system, b2ParticleStripOutput* output, b2AABB box,
								float movingMargin );
void b2FindParticleContactsStage( b2ParticleSystem* system, b2ParticleStepContext* context, int stripStart,
								  int stripEnd, int workerIndex );
void b2FindParticleBodyContactsStage( b2ParticleSystem* system, b2ParticleStepContext* context, int stripStart,
									  int stripEnd, int workerIndex );
void b2MergeParticleContactsStage( b2ParticleSystem* system, b2ParticleStepContext* context, int stripStart,
								   int stripEnd, int workerIndex );
void b2RefreshParticleBodyRefs( b2World* world, b2ParticleSystem* system );

// particle_solve.c
void b2ParticleWeightsBodyStage( b2ParticleSystem* system, b2ParticleStepContext* context, int stripStart, int stripEnd,
								 int workerIndex );
void b2ParticleWeightsStage( b2ParticleSystem* system, b2ParticleStepContext* context, int stripStart, int stripEnd,
							 int workerIndex );
void b2ParticleForceStage( b2ParticleSystem* system, b2ParticleStepContext* context, int stripStart, int stripEnd,
						   int workerIndex );
void b2ParticleGravityStage( b2ParticleSystem* system, b2ParticleStepContext* context, int stripStart, int stripEnd,
							 int workerIndex );
void b2ParticlePressureAccumulateStage( b2ParticleSystem* system, b2ParticleStepContext* context, int stripStart,
										int stripEnd, int workerIndex );
void b2ParticlePressureBodyStage( b2ParticleSystem* system, b2ParticleStepContext* context, int stripStart,
								  int stripEnd, int workerIndex );
void b2ParticlePressureStage( b2ParticleSystem* system, b2ParticleStepContext* context, int stripStart, int stripEnd,
							  int workerIndex );
void b2ParticleDampingBodyStage( b2ParticleSystem* system, b2ParticleStepContext* context, int stripStart, int stripEnd,
								 int workerIndex );
void b2ParticleDampingStage( b2ParticleSystem* system, b2ParticleStepContext* context, int stripStart, int stripEnd,
							 int workerIndex );
void b2ParticleApplyBodyImpulsesStage( b2ParticleSystem* system, b2ParticleStepContext* context, int stripStart,
									   int stripEnd, int workerIndex );
void b2ParticleLimitVelocityStage( b2ParticleSystem* system, b2ParticleStepContext* context, int stripStart,
								   int stripEnd, int workerIndex );
void b2ParticleCollisionStage( b2ParticleSystem* system, b2ParticleStepContext* context, int stripStart, int stripEnd,
							   int workerIndex );
void b2ParticleApplyCollisionImpulsesStage( b2ParticleSystem* system, b2ParticleStepContext* context, int stripStart,
											int stripEnd, int workerIndex );
void b2ParticleWallStage( b2ParticleSystem* system, b2ParticleStepContext* context, int stripStart, int stripEnd,
						  int workerIndex );
void b2ParticleIntegrateStage( b2ParticleSystem* system, b2ParticleStepContext* context, int stripStart, int stripEnd,
							   int workerIndex );

// Per stage timings of the particle step for profiling, enabled by defining B2_PARTICLE_PROFILE.
// Accumulated by the orchestrator over all systems and steps. Not thread safe across worlds.
#if defined( B2_PARTICLE_PROFILE )
typedef struct b2ParticleProfile
{
	const char* names[64];
	double ms[64];
	int count;
} b2ParticleProfile;

extern b2ParticleProfile b2_particleProfile;
void b2ParticleProfileAdd( const char* name, uint64_t ticks );
#define b2ParticleProfileBegin( ticks ) uint64_t ticks = b2GetTicks()
#define b2ParticleProfileEnd( name, ticks ) b2ParticleProfileAdd( name, ticks )
#else
#define b2ParticleProfileBegin( ticks )
#define b2ParticleProfileEnd( name, ticks )
#endif

// particle_step.c
void b2BeginParticles( b2World* world );
bool b2AdvanceParticles( b2World* world );
void b2DestroyParticleStepContext( b2ParticleStepContext* context );
void b2RecordParticleBodyVelocity( b2World* world, int bodyId, const b2BodyState* state );

// Run fcn over [0, itemCount) in blocks of blockSize items. Called from a serial stage this spreads
// the blocks over the tasks of the particle batch and returns when all blocks are done. Otherwise, or
// if the batch has a single task, it runs fcn( context, 0, itemCount, 0 ) on the calling thread.
void b2ParticleParallelFor( b2World* world, b2ParticleRangeFcn* fcn, void* fcnContext, int itemCount, int blockSize );

// M2 declarations below

// particle_system.c
void b2RequestParticleDepths( b2ParticleSystem* system );
void b2RequestParticleExpirationTimes( b2ParticleSystem* system );
int b2GetQuantizedTimeElapsed( const b2ParticleSystem* system );
void b2SolveParticleLifetimes( b2ParticleSystem* system, float timeStep );
void b2SetParticleLifetimeInternal( b2ParticleSystem* system, int index, float lifetime );
void b2DestroyOldestParticleInternal( b2ParticleSystem* system, int index );
b2ParticleSystem* b2GetUnlockedParticleSystem( b2ParticleSystemId systemId, b2World** worldOut );

// particle_group.c
void b2UpdateGroupStatistics( b2World* world, b2ParticleSystem* system );
bool b2TestPointInProxy( const b2ShapeProxy* proxy, const b2Polygon* polygon, b2Vec2 point );
b2Polygon b2MakeProxyPolygon( const b2ShapeProxy* proxy );

// particle_pairs.c
typedef enum b2ParticleConnectionKind
{
	// LiquidFun's default ConnectionFilter: everything is necessary
	b2_particleConnectAll,

	// JoinParticleGroupsFilter: connect particles of groupA (index) with particles of other groups
	b2_particleConnectJoin,

	// ReactiveFilter: only connections with a reactive particle are necessary
	b2_particleConnectReactive,
} b2ParticleConnectionKind;

typedef struct b2ParticleConnectionFilter
{
	b2ParticleConnectionKind kind;
	int groupIndex;
} b2ParticleConnectionFilter;

void b2FindParticleContactsInSet( b2World* world, b2ParticleSystem* system, const int* indices, int count,
								  b2Array( b2ParticleContact ) * contacts );
void b2FindParticleContactsInSetRange( b2World* world, b2ParticleSystem* system, const int* indices, int count,
									   float range, b2Array( b2ParticleContact ) * contacts );
void b2UpdatePairsAndTriads( b2World* world, b2ParticleSystem* system, b2ParticleConnectionFilter filter,
							 int joinGroupB, const b2ParticleContact* contacts, int contactCount );
bool b2ShouldConnectParticles( const b2ParticleSystem* system, b2ParticleConnectionFilter filter, int a, int b,
							   int joinGroupB );
void b2RemapParticlesAfterSort( b2ParticleSystem* system, const int* permutation );
void b2RemapParticlesAfterCompaction( b2ParticleSystem* system, const int* newIndices, int oldCount );
void b2ParticleReactiveStage( b2ParticleSystem* system, b2ParticleStepContext* context, int stripStart, int stripEnd,
							  int workerIndex );
void b2ParticlePendingForceStage( b2ParticleSystem* system, b2ParticleStepContext* context, int stripStart,
								  int stripEnd, int workerIndex );
void b2ParticleElasticStage( b2ParticleSystem* system, b2ParticleStepContext* context, int stripStart, int stripEnd,
							 int workerIndex );
void b2ParticleSpringStage( b2ParticleSystem* system, b2ParticleStepContext* context, int stripStart, int stripEnd,
							int workerIndex );
void b2ParticleBarrierStage( b2ParticleSystem* system, b2ParticleStepContext* context, int stripStart, int stripEnd,
							 int workerIndex );

// particle_gum.c
float b2GetGumBondRange( const b2ParticleSystem* system );
void b2CreateGumBonds( b2World* world, b2ParticleSystem* system, const b2ParticleConnectionFilter* filter,
					   int joinGroupB, const b2ParticleContact* contacts, int contactCount );
void b2ParticleGumBondStage( b2ParticleSystem* system, b2ParticleStepContext* context, int stripStart, int stripEnd,
							 int workerIndex );
void b2ParticleGumStage( b2ParticleSystem* system, b2ParticleStepContext* context, int stripStart, int stripEnd,
						 int workerIndex );
void b2ParticleAdhesionBodyStage( b2ParticleSystem* system, b2ParticleStepContext* context, int stripStart,
								  int stripEnd, int workerIndex );

// particle_query.c
typedef bool b2ParticleCellFcn( int index, void* context );
void b2QueryParticleCellsInStep( const b2ParticleSystem* system, int indexA, int indexB, b2ParticleCellFcn* fcn,
								 void* context );
void b2InvalidateParticleQueries( b2ParticleSystem* system );
void b2FreeParticleQueryIndex( b2ParticleSystem* system );

// particle_solve.c
void b2ParticleLifetimesStage( b2ParticleSystem* system, b2ParticleStepContext* context, int stripStart, int stripEnd,
							   int workerIndex );
void b2ParticleStrictContactStage( b2ParticleSystem* system, b2ParticleStepContext* context, int stripStart,
								   int stripEnd, int workerIndex );
void b2ParticleDepthStage( b2ParticleSystem* system, b2ParticleStepContext* context, int stripStart, int stripEnd,
						   int workerIndex );
void b2ParticleViscousBodyStage( b2ParticleSystem* system, b2ParticleStepContext* context, int stripStart, int stripEnd,
								 int workerIndex );
void b2ParticleViscousStage( b2ParticleSystem* system, b2ParticleStepContext* context, int stripStart, int stripEnd,
							 int workerIndex );
void b2ParticleRepulsiveStage( b2ParticleSystem* system, b2ParticleStepContext* context, int stripStart, int stripEnd,
							   int workerIndex );
void b2ParticlePowderStage( b2ParticleSystem* system, b2ParticleStepContext* context, int stripStart, int stripEnd,
							int workerIndex );
void b2ParticleTensileClearStage( b2ParticleSystem* system, b2ParticleStepContext* context, int stripStart,
								  int stripEnd, int workerIndex );
void b2ParticleTensileAccumulateStage( b2ParticleSystem* system, b2ParticleStepContext* context, int stripStart,
									   int stripEnd, int workerIndex );
void b2ParticleTensileStage( b2ParticleSystem* system, b2ParticleStepContext* context, int stripStart, int stripEnd,
							 int workerIndex );
void b2ParticleSolidStage( b2ParticleSystem* system, b2ParticleStepContext* context, int stripStart, int stripEnd,
						   int workerIndex );
void b2ParticleColorMixingStage( b2ParticleSystem* system, b2ParticleStepContext* context, int stripStart, int stripEnd,
								 int workerIndex );
void b2ParticleStaticPressureIteration( b2ParticleSystem* system, b2ParticleStepContext* context, int stripStart,
										int stripEnd, int iteration );
void b2ParticleStaticPressureFinishStage( b2ParticleSystem* system, b2ParticleStepContext* context, int stripStart,
										  int stripEnd, int workerIndex );
void b2ParticleExtraDampingBodyStage( b2ParticleSystem* system, b2ParticleStepContext* context, int stripStart,
									  int stripEnd, int workerIndex );
void b2ParticleRigidStatisticsStage( b2ParticleSystem* system, b2ParticleStepContext* context, int stripStart,
									 int stripEnd, int workerIndex );
void b2ParticleRigidDampingStage( b2ParticleSystem* system, b2ParticleStepContext* context, int stripStart,
								  int stripEnd, int workerIndex );
void b2ParticleRigidPrepareStage( b2ParticleSystem* system, b2ParticleStepContext* context, int stripStart,
								  int stripEnd, int workerIndex );
void b2ParticleRigidStage( b2ParticleSystem* system, b2ParticleStepContext* context, int stripStart, int stripEnd,
						   int workerIndex );
