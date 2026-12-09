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

#include "box2d/constants.h"
#include "box2d/particle.h"
#include "box2d/types.h"

typedef struct b2BodyState b2BodyState;
typedef struct b2Shape b2Shape;
typedef struct b2World b2World;

// Minimum number of particles per strip. Strips hold whole grid rows. The strip partition sets the
// order of the colored stages, so changing it changes results (deterministically).
#ifndef B2_PARTICLE_STRIP_TARGET
#define B2_PARTICLE_STRIP_TARGET 1024
#endif

// LiquidFun tuning constants (b2_common.h)
#define B2_PARTICLE_STRIDE 0.75f
#define B2_MIN_PARTICLE_WEIGHT 1.0f
#define B2_MAX_PARTICLE_PRESSURE 0.25f
#define B2_MAX_PARTICLE_FORCE 0.5f
#define B2_MIN_PARTICLE_BUFFER_CAPACITY 256

// Internal group flags, values match LiquidFun
enum b2ParticleGroupInternalFlags
{
	b2_particleGroupWillBeDestroyed = 1 << 3,
	b2_particleGroupNeedsUpdateDepth = 1 << 4,
	b2_particleGroupInternalMask = b2_particleGroupWillBeDestroyed | b2_particleGroupNeedsUpdateDepth,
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

// A system with fewer particles than this per task uses fewer tasks
#define B2_PARTICLE_PARTICLES_PER_TASK B2_PARTICLE_STRIP_TARGET

// Parallel loops (b2ParticleParallelFor) per iteration budgeted in the slot array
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
void b2QueryParticleCandidates( b2World* world, b2ParticleSystem* system, b2ParticleStripOutput* output, b2AABB box );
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

// Run fcn over [0, itemCount) in blocks of blockSize items. Called from a serial stage this spreads
// the blocks over the tasks of the particle batch and returns when all blocks are done. Otherwise, or
// if the batch has a single task, it runs fcn( context, 0, itemCount, 0 ) on the calling thread.
void b2ParticleParallelFor( b2World* world, b2ParticleRangeFcn* fcn, void* fcnContext, int itemCount, int blockSize );
