// SPDX-FileCopyrightText: 2026 Erin Catto
// SPDX-License-Identifier: MIT

#include "body.h"
#include "core.h"
#include "particle_system.h"
#include "physics_world.h"
#include "platform.h"
#include "solver.h"
#include "solver_set.h"
#include "task.h"

#include <limits.h>
#include <string.h>

// The particle step is driven by a stage table. Adding a solver pass is one function and one table
// row. Each particle system stages one batch per step: up to workerCount persistent tasks that run all
// iterations and all stages of the system. This keeps the task count per step independent of the
// number of stages and iterations, which matters for hosts with a per step task budget.
//
// The first task to arrive claims the orchestrator role (as the rigid body solver in solver.c). The
// orchestrator walks the stage table for every iteration. It runs serial stages itself. For a per
// strip stage, for each colour of a colored stage and for a parallel loop of a serial stage it writes
// a slot (function, colour, item count, block size), publishes the slot by bumping an atomic
// sequence, claims blocks like any worker and waits until all blocks of the slot are done. The other
// tasks spin until the sequence changes, claim blocks of the published slot and finally exit when the
// orchestrator publishes the done sentinel. A block is claimed by a CAS of its stamp to the sequence
// of the slot. Slots are never reused within a batch and stamps only grow, so a late worker can never
// claim a block of a slot that is already complete. The orchestrator alone can complete every stage,
// so a host that runs the tasks of a batch one after another, in any order, works.

typedef enum b2ParticleStageKind
{
	b2_particleStageSerial,
	b2_particleStagePerStrip,
	b2_particleStageColored,
} b2ParticleStageKind;

// Conditions on the system state, in addition to the flag conditions
enum b2ParticleStageCondition
{
	b2_particleStageNeedsForce = 1 << 0,
	b2_particleStageNeedsContacts = 1 << 1,
	b2_particleStageNeedsBodyContacts = 1 << 2,
	b2_particleStageNeedsStrictContactCheck = 1 << 3,
	b2_particleStageNeedsGumBonds = 1 << 4,

	// Static pressure iteration k runs if k < staticPressureIterations. Bits 8 to 15.
	b2_particleStageStaticPressureIteration0 = 1 << 8,
};

typedef struct b2ParticleStage
{
	const char* name;
	b2ParticleStageKind kind;
	b2ParticleStageFcn* fcn;

	// Run only if any of these flags are present, 0 means always
	uint32_t particleFlags;
	uint32_t groupFlags;

	// b2ParticleStageCondition
	uint32_t conditions;
} b2ParticleStage;

static void b2ParticleZombieStage( b2ParticleSystem* system, b2ParticleStepContext* context, int stripStart,
								   int stripEnd, int workerIndex )
{
	B2_UNUSED( stripStart, stripEnd, workerIndex );
	b2RemoveZombieParticles( context->world, system );
}

static void b2ParticleSortStage( b2ParticleSystem* system, b2ParticleStepContext* context, int stripStart, int stripEnd,
								 int workerIndex )
{
	B2_UNUSED( stripStart, stripEnd, workerIndex );
	b2SortParticles( context->world, system );
}

// Static pressure iterations run as parallel stages, see b2ParticleStaticPressureIteration
#define B2_STATIC_PRESSURE_STAGE( T )                                                                                  \
	static void b2ParticleStaticPressureStage##T( b2ParticleSystem* system, b2ParticleStepContext* context,            \
												  int stripStart, int stripEnd, int workerIndex )                      \
	{                                                                                                                  \
		B2_UNUSED( workerIndex );                                                                                      \
		b2ParticleStaticPressureIteration( system, context, stripStart, stripEnd, T );                                 \
	}

B2_STATIC_PRESSURE_STAGE( 0 )
B2_STATIC_PRESSURE_STAGE( 1 )
B2_STATIC_PRESSURE_STAGE( 2 )
B2_STATIC_PRESSURE_STAGE( 3 )
B2_STATIC_PRESSURE_STAGE( 4 )
B2_STATIC_PRESSURE_STAGE( 5 )
B2_STATIC_PRESSURE_STAGE( 6 )
B2_STATIC_PRESSURE_STAGE( 7 )

#undef B2_STATIC_PRESSURE_STAGE

_Static_assert( B2_PARTICLE_PARALLEL_STATIC_PRESSURE_ITERATIONS == 8, "static pressure stage rows" );

#define B2_SP_ITERATION( T ) ( b2_particleStageStaticPressureIteration0 << ( T ) )

// Per iteration stage order of LiquidFun b2ParticleSystem::Solve. Lifetimes only run in the first
// iteration of a step (see b2ParticleLifetimesStage).
// clang-format off
static const b2ParticleStage b2_particleStages[] = {
	{ "lifetimes",			 b2_particleStageSerial,   b2ParticleLifetimesStage,			  0, 0, 0 },
	{ "zombies",			 b2_particleStageSerial,   b2ParticleZombieStage,				  b2_zombieParticle, 0, 0 },
	{ "sort",				 b2_particleStageSerial,   b2ParticleSortStage,					  0, 0, 0 },
	{ "contacts",			 b2_particleStagePerStrip, b2FindParticleContactsStage,			  0, 0, 0 },
	{ "body contacts",		 b2_particleStagePerStrip, b2FindParticleBodyContactsStage,		  0, 0, 0 },
	{ "strict contacts",	 b2_particleStagePerStrip, b2ParticleStrictContactStage,		  0, 0, b2_particleStageNeedsStrictContactCheck },
	{ "merge contacts",		 b2_particleStageSerial,   b2MergeParticleContactsStage,		  0, 0, 0 },
	{ "body weights",		 b2_particleStagePerStrip, b2ParticleWeightsBodyStage,			  0, 0, 0 },
	{ "weights",			 b2_particleStageColored,  b2ParticleWeightsStage,				  0, 0, b2_particleStageNeedsContacts },
	{ "depth",				 b2_particleStageSerial,   b2ParticleDepthStage,				  0, b2_particleGroupNeedsUpdateDepth, 0 },
	{ "reactive",			 b2_particleStageSerial,   b2ParticleReactiveStage,				  b2_reactiveParticle, 0, 0 },
	{ "gum bonds",			 b2_particleStageSerial,   b2ParticleGumBondStage,				  b2_gumParticle, 0, b2_particleStageNeedsContacts },
	{ "force",				 b2_particleStagePerStrip, b2ParticleForceStage,				  0, 0, b2_particleStageNeedsForce },
	{ "pending forces",		 b2_particleStageSerial,   b2ParticlePendingForceStage,			  0, 0, 0 },
	{ "body viscous",		 b2_particleStagePerStrip, b2ParticleViscousBodyStage,			  b2_viscousParticle, 0, b2_particleStageNeedsBodyContacts },
	{ "body viscous apply",	 b2_particleStageSerial,   b2ParticleApplyBodyImpulsesStage,	  b2_viscousParticle, 0, b2_particleStageNeedsBodyContacts },
	{ "viscous",			 b2_particleStageColored,  b2ParticleViscousStage,				  b2_viscousParticle, 0, b2_particleStageNeedsContacts },
	{ "repulsive",			 b2_particleStageColored,  b2ParticleRepulsiveStage,			  b2_repulsiveParticle, 0, b2_particleStageNeedsContacts },
	{ "powder",				 b2_particleStageColored,  b2ParticlePowderStage,				  b2_powderParticle, 0, b2_particleStageNeedsContacts },
	{ "tensile clear",		 b2_particleStagePerStrip, b2ParticleTensileClearStage,			  b2_tensileParticle, 0, b2_particleStageNeedsContacts },
	{ "tensile accumulate",	 b2_particleStageColored,  b2ParticleTensileAccumulateStage,	  b2_tensileParticle, 0, b2_particleStageNeedsContacts },
	{ "tensile",			 b2_particleStageColored,  b2ParticleTensileStage,				  b2_tensileParticle, 0, b2_particleStageNeedsContacts },
	{ "solid",				 b2_particleStageColored,  b2ParticleSolidStage,				  0, b2_solidParticleGroup, b2_particleStageNeedsContacts },
	{ "color mixing",		 b2_particleStageColored,  b2ParticleColorMixingStage,			  b2_colorMixingParticle, 0, b2_particleStageNeedsContacts },
	{ "gravity",			 b2_particleStagePerStrip, b2ParticleGravityStage,				  0, 0, 0 },
	{ "static pressure 0",	 b2_particleStagePerStrip, b2ParticleStaticPressureStage0,		  b2_staticPressureParticle, 0, B2_SP_ITERATION( 0 ) },
	{ "static pressure 1",	 b2_particleStagePerStrip, b2ParticleStaticPressureStage1,		  b2_staticPressureParticle, 0, B2_SP_ITERATION( 1 ) },
	{ "static pressure 2",	 b2_particleStagePerStrip, b2ParticleStaticPressureStage2,		  b2_staticPressureParticle, 0, B2_SP_ITERATION( 2 ) },
	{ "static pressure 3",	 b2_particleStagePerStrip, b2ParticleStaticPressureStage3,		  b2_staticPressureParticle, 0, B2_SP_ITERATION( 3 ) },
	{ "static pressure 4",	 b2_particleStagePerStrip, b2ParticleStaticPressureStage4,		  b2_staticPressureParticle, 0, B2_SP_ITERATION( 4 ) },
	{ "static pressure 5",	 b2_particleStagePerStrip, b2ParticleStaticPressureStage5,		  b2_staticPressureParticle, 0, B2_SP_ITERATION( 5 ) },
	{ "static pressure 6",	 b2_particleStagePerStrip, b2ParticleStaticPressureStage6,		  b2_staticPressureParticle, 0, B2_SP_ITERATION( 6 ) },
	{ "static pressure 7",	 b2_particleStagePerStrip, b2ParticleStaticPressureStage7,		  b2_staticPressureParticle, 0, B2_SP_ITERATION( 7 ) },
	{ "static pressure end", b2_particleStageSerial,   b2ParticleStaticPressureFinishStage,	  b2_staticPressureParticle, 0, 0 },
	{ "pressure accumulate", b2_particleStagePerStrip, b2ParticlePressureAccumulateStage,	  0, 0, 0 },
	{ "body pressure",		 b2_particleStagePerStrip, b2ParticlePressureBodyStage,			  0, 0, b2_particleStageNeedsBodyContacts },
	{ "body pressure apply", b2_particleStageSerial,   b2ParticleApplyBodyImpulsesStage,	  0, 0, b2_particleStageNeedsBodyContacts },
	{ "pressure",			 b2_particleStageColored,  b2ParticlePressureStage,				  0, 0, b2_particleStageNeedsContacts },
	{ "body damping",		 b2_particleStagePerStrip, b2ParticleDampingBodyStage,			  0, 0, b2_particleStageNeedsBodyContacts },
	{ "body damping apply",	 b2_particleStageSerial,   b2ParticleApplyBodyImpulsesStage,	  0, 0, b2_particleStageNeedsBodyContacts },
	{ "damping",			 b2_particleStageColored,  b2ParticleDampingStage,				  0, 0, b2_particleStageNeedsContacts },
	{ "extra damping",		 b2_particleStagePerStrip, b2ParticleExtraDampingBodyStage,		  B2_PARTICLE_EXTRA_DAMPING_FLAGS, 0, b2_particleStageNeedsBodyContacts },
	{ "extra damping apply", b2_particleStageSerial,   b2ParticleApplyBodyImpulsesStage,	  B2_PARTICLE_EXTRA_DAMPING_FLAGS, 0, b2_particleStageNeedsBodyContacts },
	{ "elastic",			 b2_particleStageSerial,   b2ParticleElasticStage,				  b2_elasticParticle, 0, 0 },
	{ "spring",				 b2_particleStageSerial,   b2ParticleSpringStage,				  b2_springParticle, 0, 0 },
	{ "gum",				 b2_particleStageSerial,   b2ParticleGumStage,					  0, 0, b2_particleStageNeedsGumBonds },
	{ "body adhesion",		 b2_particleStagePerStrip, b2ParticleAdhesionBodyStage,			  b2_adhesiveParticle, 0, b2_particleStageNeedsBodyContacts },
	{ "body adhesion apply", b2_particleStageSerial,   b2ParticleApplyBodyImpulsesStage,	  b2_adhesiveParticle, 0, b2_particleStageNeedsBodyContacts },
	{ "limit velocity",		 b2_particleStagePerStrip, b2ParticleLimitVelocityStage,		  0, 0, 0 },
	{ "rigid statistics",	 b2_particleStageSerial,   b2ParticleRigidStatisticsStage,		  0, b2_rigidParticleGroup, 0 },
	{ "rigid damping",		 b2_particleStageSerial,   b2ParticleRigidDampingStage,			  0, b2_rigidParticleGroup, 0 },
	{ "barrier",			 b2_particleStageSerial,   b2ParticleBarrierStage,				  b2_barrierParticle, 0, 0 },
	{ "collision",			 b2_particleStagePerStrip, b2ParticleCollisionStage,			  0, 0, 0 },
	{ "collision apply",	 b2_particleStageSerial,   b2ParticleApplyCollisionImpulsesStage, 0, 0, 0 },
	{ "rigid prepare",		 b2_particleStageSerial,   b2ParticleRigidPrepareStage,			  0, b2_rigidParticleGroup, 0 },
	{ "rigid",				 b2_particleStagePerStrip, b2ParticleRigidStage,				  0, b2_rigidParticleGroup, 0 },
	{ "wall",				 b2_particleStagePerStrip, b2ParticleWallStage,					  b2_wallParticle, 0, 0 },
	{ "integrate",			 b2_particleStagePerStrip, b2ParticleIntegrateStage,			  0, 0, 0 },
};
// clang-format on

#undef B2_SP_ITERATION

#define B2_PARTICLE_STAGE_COUNT B2_ARRAY_COUNT( b2_particleStages )

static bool b2IsParticleStageActive( const b2ParticleStage* stage, const b2ParticleSystem* system )
{
	if ( stage->particleFlags != 0 && ( system->allParticleFlags & stage->particleFlags ) == 0 )
	{
		return false;
	}

	if ( stage->groupFlags != 0 && ( system->allGroupFlags & stage->groupFlags ) == 0 )
	{
		return false;
	}

	uint32_t conditions = stage->conditions;
	if ( ( conditions & b2_particleStageNeedsForce ) && system->hasForce == false )
	{
		return false;
	}

	if ( ( conditions & b2_particleStageNeedsContacts ) && system->contacts.count == 0 )
	{
		return false;
	}

	if ( ( conditions & b2_particleStageNeedsBodyContacts ) && system->bodyContacts.count == 0 )
	{
		return false;
	}

	if ( ( conditions & b2_particleStageNeedsStrictContactCheck ) && system->def.strictContactCheck == false )
	{
		return false;
	}

	if ( ( conditions & b2_particleStageNeedsGumBonds ) && system->gumBonds.count == 0 )
	{
		return false;
	}

	uint32_t staticPressureBits = ( conditions >> 8 ) & 0xFF;
	if ( staticPressureBits != 0 )
	{
		int iteration = 0;
		while ( ( staticPressureBits & 1 ) == 0 )
		{
			staticPressureBits >>= 1;
			iteration += 1;
		}

		if ( iteration >= system->def.staticPressureIterations )
		{
			return false;
		}
	}

	return true;
}

// Returns true if the system needs simulation this step.
static bool b2BeginParticleSystem( b2World* world, b2ParticleStepContext* context, b2ParticleSystem* system )
{
	float timeStep = world->stepContext->dt;

	if ( system->paused || timeStep <= 0.0f || system->count == 0 )
	{
		// As LiquidFun, lifetimes advance and zombies are removed even when paused (or when dt = 0).
		// Otherwise lifetimes run in the first iteration (b2ParticleLifetimesStage).
		if ( system->count > 0 )
		{
			b2SolveParticleLifetimes( system, timeStep );
		}

		if ( system->allParticleFlags & b2_zombieParticle )
		{
			b2RemoveZombieParticles( world, system );
		}

		if ( system->needsUpdateAllGroupFlags )
		{
			b2UpdateAllGroupFlags( world, system );
		}

		return false;
	}

	if ( system->needsUpdateAllParticleFlags )
	{
		b2UpdateAllParticleFlags( system );
	}

	if ( system->needsUpdateAllGroupFlags )
	{
		b2UpdateAllGroupFlags( world, system );
	}

	// As LiquidFun, the sub-step of each particle iteration
	int iterationCount = system->def.iterationCount;
	context->dt = timeStep / (float)iterationCount;
	context->inv_dt = ( 1.0f / timeStep ) * (float)iterationCount;
	context->iteration = 0;
	context->stageIndex = 0;
	context->color = 0;
	return true;
}

static void b2EndParticleSystem( b2ParticleSystem* system )
{
	// Forces are applied in every iteration of the step and cleared after the last one
	if ( system->hasForce )
	{
		memset( system->buffers.forces, 0, system->count * sizeof( b2Vec2 ) );
		system->hasForce = false;
	}

	system->stamp += 1;
}


#define B2_PARTICLE_DONE_SEQUENCE INT_MAX

// Stagger the first block of each task so tasks tend to process the same strips in every stage, as
// GetWorkerStartIndex in solver.c
static int b2GetParticleStartBlock( int workerIndex, int blockCount, int taskCount )
{
	if ( blockCount <= taskCount )
	{
		return workerIndex < blockCount ? workerIndex : B2_NULL_INDEX;
	}

	int blocksPerTask = blockCount / taskCount;
	int remainder = blockCount - blocksPerTask * taskCount;
	return blocksPerTask * workerIndex + b2MinInt( remainder, workerIndex );
}

static void b2RunParticleBlock( b2ParticleStepContext* context, const b2ParticleStageSlot* slot, int blockIndex,
								int workerIndex )
{
	int start = blockIndex * slot->blockSize;
	int end = b2MinInt( start + slot->blockSize, slot->itemCount );
	B2_ASSERT( start < end );

	switch ( slot->kind )
	{
		case b2_particleSlotStrips:
			slot->stageFcn( context->system, context, start, end, workerIndex );
			break;

		case b2_particleSlotColored:
			for ( int i = start; i < end; ++i )
			{
				int stripIndex = 2 * i + slot->color;
				slot->stageFcn( context->system, context, stripIndex, stripIndex + 1, workerIndex );
			}
			break;

		case b2_particleSlotRange:
			slot->rangeFcn( slot->rangeContext, start, end, workerIndex );
			break;

		default:
			B2_ASSERT( false );
			break;
	}
}

// Claim and run blocks of a published slot. Each task starts at its own block and sweeps the ring.
static void b2ExecuteParticleSlot( b2ParticleStepContext* context, b2ParticleStageSlot* slot, int sequence,
								   int workerIndex, bool orchestrator )
{
	b2TracyCZoneNC( particle_slot, "Particle Slot", b2_colorDeepSkyBlue, true );

	int blockCount = slot->blockCount;
	int startIndex = b2GetParticleStartBlock( workerIndex, blockCount, context->taskCount );
	if ( startIndex == B2_NULL_INDEX )
	{
		if ( orchestrator == false )
		{
			b2TracyCZoneEnd( particle_slot );
			return;
		}

		startIndex = 0;
	}

	b2AtomicInt* stamps = context->blockStamps;
	int completedCount = 0;
	int blockIndex = startIndex;
	for ( int i = 0; i < blockCount; ++i )
	{
		// Stamps only grow. A block with a stamp below the sequence is unclaimed in this slot.
		int stamp = b2AtomicLoadInt( stamps + blockIndex );
		if ( stamp < sequence && b2AtomicCompareExchangeInt( stamps + blockIndex, stamp, sequence ) )
		{
			b2RunParticleBlock( context, slot, blockIndex, workerIndex );
			completedCount += 1;
		}

		blockIndex += 1;
		if ( blockIndex == blockCount )
		{
			blockIndex = 0;
		}
	}

	if ( completedCount > 0 )
	{
		b2AtomicFetchAddInt( &slot->completionCount, completedCount );
	}

	b2TracyCZoneEnd( particle_slot );
}

// Orchestrator: run a slot to completion, in parallel if possible.
static void b2RunParticleSlot( b2ParticleStepContext* context, const b2ParticleStageSlot* desc )
{
	int itemCount = desc->itemCount;
	if ( itemCount <= 0 )
	{
		return;
	}

	b2ParticleStageSlot local = *desc;
	int blockSize = b2MaxInt( 1, local.blockSize );
	int blockCount = ( itemCount + blockSize - 1 ) / blockSize;

	// Respect the stamp capacity by growing the blocks
	int stampCapacity = context->blockStampCapacity;
	if ( blockCount > stampCapacity && stampCapacity > 0 )
	{
		blockSize = ( itemCount + stampCapacity - 1 ) / stampCapacity;
		blockCount = ( itemCount + blockSize - 1 ) / blockSize;
	}

	local.blockSize = blockSize;
	local.blockCount = blockCount;

	int workerIndex = context->orchestratorIndex;

	// Run inline when there is nobody to share with, or when the slot budget is exhausted
	if ( context->taskCount == 1 || blockCount == 1 || context->slotCount == context->slotCapacity )
	{
		if ( context->taskCount > 1 && blockCount > 1 )
		{
			context->stepInlineSlotCount += 1;
		}

		for ( int i = 0; i < blockCount; ++i )
		{
			b2RunParticleBlock( context, &local, i, workerIndex );
		}
		return;
	}

	b2ParticleStageSlot* slot = context->slots + context->slotCount;
	*slot = local;
	b2AtomicStoreInt( &slot->completionCount, 0 );
	context->slotCount += 1;
	int sequence = context->slotCount;
	context->stepMaxSlotCount = b2MaxInt( context->stepMaxSlotCount, sequence );

	// Publish. The store is sequentially consistent so the slot is visible to workers that see it.
	b2AtomicStoreInt( &context->stageSequence, sequence );

	b2ExecuteParticleSlot( context, slot, sequence, workerIndex, true );

	// Wait for the other tasks to finish their blocks
	while ( b2AtomicLoadInt( &slot->completionCount ) != blockCount )
	{
		b2Pause();
	}
}

void b2ParticleParallelFor( b2World* world, b2ParticleRangeFcn* fcn, void* fcnContext, int itemCount, int blockSize )
{
	if ( itemCount <= 0 )
	{
		return;
	}

	b2ParticleStepContext* context = &world->particleStepContext;
	if ( context->orchestrating == false )
	{
		fcn( fcnContext, 0, itemCount, 0 );
		return;
	}

	b2ParticleStageSlot slot = {
		.rangeFcn = fcn,
		.rangeContext = fcnContext,
		.kind = b2_particleSlotRange,
		.itemCount = itemCount,
		.blockSize = blockSize,
	};
	b2RunParticleSlot( context, &slot );
}

#if defined( B2_PARTICLE_PROFILE )
b2ParticleProfile b2_particleProfile;

void b2ParticleProfileAdd( const char* name, uint64_t ticks )
{
	float ms = b2GetMilliseconds( ticks );
	b2ParticleProfile* profile = &b2_particleProfile;
	for ( int i = 0; i < profile->count; ++i )
	{
		if ( profile->names[i] == name )
		{
			profile->ms[i] += (double)ms;
			return;
		}
	}

	if ( profile->count < B2_ARRAY_COUNT( profile->names ) )
	{
		profile->names[profile->count] = name;
		profile->ms[profile->count] = (double)ms;
		profile->count += 1;
	}
}
#endif

// Orchestrator: all iterations and stages of the current system
static void b2SolveParticleSystem( b2ParticleStepContext* context )
{
	b2ParticleSystem* system = context->system;
	int iterationCount = system->def.iterationCount;
	int workerIndex = context->orchestratorIndex;

	for ( int iteration = 0; iteration < iterationCount; ++iteration )
	{
		context->iteration = iteration;

		for ( int stageIndex = 0; stageIndex < B2_PARTICLE_STAGE_COUNT; ++stageIndex )
		{
			const b2ParticleStage* stage = b2_particleStages + stageIndex;
			if ( b2IsParticleStageActive( stage, system ) == false )
			{
				continue;
			}

			b2ParticleProfileBegin( stageTicks );

			context->stageIndex = stageIndex;
			context->color = 0;
			int stripCount = system->strips.count;

			switch ( stage->kind )
			{
				case b2_particleStageSerial:
				{
					b2TracyCZoneNC( particle_serial, "Particle Serial", b2_colorDeepSkyBlue, true );
					stage->fcn( system, context, 0, stripCount, workerIndex );
					b2TracyCZoneEnd( particle_serial );
				}
				break;

				case b2_particleStagePerStrip:
				{
					b2ParticleStageSlot slot = {
						.stageFcn = stage->fcn,
						.kind = b2_particleSlotStrips,
						.itemCount = stripCount,
						.blockSize = B2_PARTICLE_STRIPS_PER_BLOCK,
					};
					b2RunParticleSlot( context, &slot );
				}
				break;

				case b2_particleStageColored:
				{
					for ( int color = 0; color < 2; ++color )
					{
						context->color = color;
						b2ParticleStageSlot slot = {
							.stageFcn = stage->fcn,
							.kind = b2_particleSlotColored,
							.color = color,
							.itemCount = color == 0 ? ( stripCount + 1 ) / 2 : stripCount / 2,
							.blockSize = B2_PARTICLE_STRIPS_PER_BLOCK,
						};
						b2RunParticleSlot( context, &slot );
					}
				}
				break;

				default:
					B2_ASSERT( false );
					break;
			}

			b2ParticleProfileEnd( stage->name, stageTicks );
		}
	}
}

// The persistent task of a particle batch
static void b2ParticleTask( void* taskContext )
{
	b2ParticleWorker* worker = taskContext;
	b2ParticleStepContext* context = worker->context;
	int workerIndex = worker->workerIndex;

	if ( b2AtomicCompareExchangeInt( &context->orchestratorClaimed, 0, 1 ) )
	{
		b2TracyCZoneNC( particle_orchestrator, "Particle Orchestrator", b2_colorDeepSkyBlue, true );

		context->orchestratorIndex = workerIndex;
		context->orchestrating = true;
		b2SolveParticleSystem( context );
		context->orchestrating = false;

		// Signal the workers to exit
		b2AtomicStoreInt( &context->stageSequence, B2_PARTICLE_DONE_SEQUENCE );

		b2TracyCZoneEnd( particle_orchestrator );
		return;
	}

	// Worker: spin until a slot is published, as b2SolverTask
	int lastSequence = 0;
	for ( ;; )
	{
		int sequence;
		int spinCount = 0;
		while ( ( sequence = b2AtomicLoadInt( &context->stageSequence ) ) == lastSequence )
		{
			if ( spinCount > 5 )
			{
				b2Yield();
				spinCount = 0;
			}
			else
			{
				b2Pause();
				b2Pause();
				spinCount += 1;
			}
		}

		if ( sequence == B2_PARTICLE_DONE_SEQUENCE )
		{
			break;
		}

		B2_ASSERT( 0 < sequence && sequence <= context->slotCapacity );
		b2ExecuteParticleSlot( context, context->slots + sequence - 1, sequence, workerIndex, false );
		lastSequence = sequence;
	}
}

// Stage the batch of a system: size the slots and stamps and add the tasks.
static void b2StageParticleSystem( b2World* world, b2ParticleStepContext* context, b2ParticleSystem* system )
{
	b2StepContext* stepContext = world->stepContext;
	int count = system->count;

	// Every strip but the last holds at least B2_PARTICLE_STRIP_TARGET particles. Zombie removal only
	// lowers the count during the step.
	int maxStripCount = count / B2_PARTICLE_STRIP_TARGET + 1;
	int taskCount = b2ClampInt( count / B2_PARTICLE_PARTICLES_PER_TASK, 1, world->workerCount );
	B2_ASSERT( taskCount <= B2_MAX_WORKERS );

	int slotCapacity = system->def.iterationCount * ( 2 * B2_PARTICLE_STAGE_COUNT + B2_PARTICLE_RANGE_SLOTS_PER_ITERATION );
	if ( context->slotCapacity < slotCapacity )
	{
		b2Free( context->slots, context->slotCapacity * sizeof( b2ParticleStageSlot ) );
		context->slots = b2Alloc( slotCapacity * sizeof( b2ParticleStageSlot ) );
		context->slotCapacity = slotCapacity;
	}

	int stampCapacity = b2MaxInt( maxStripCount, B2_PARTICLE_MAX_RANGE_BLOCKS );
	if ( context->blockStampCapacity < stampCapacity )
	{
		b2Free( context->blockStamps, context->blockStampCapacity * sizeof( b2AtomicInt ) );
		context->blockStamps = b2Alloc( stampCapacity * sizeof( b2AtomicInt ) );
		context->blockStampCapacity = stampCapacity;
	}

	// Tasks have not started yet, so plain stores are fine. The task system publishes them.
	memset( context->blockStamps, 0, context->blockStampCapacity * sizeof( b2AtomicInt ) );
	context->slotCount = 0;
	context->taskCount = taskCount;
	context->orchestratorIndex = B2_NULL_INDEX;
	context->orchestrating = false;
	b2AtomicStoreInt( &context->orchestratorClaimed, 0 );
	b2AtomicStoreInt( &context->stageSequence, 0 );

	for ( int i = 0; i < taskCount; ++i )
	{
		b2ParticleWorker* worker = context->workers + i;
		worker->context = context;
		worker->workerIndex = i;
		b2AddTask( stepContext, b2_taskParticles, b2ParticleTask, worker );
	}

	context->stepTaskCount += taskCount;
}

void b2BeginParticles( b2World* world )
{
	// The slot and stamp arrays persist across steps
	b2ParticleStepContext* context = &world->particleStepContext;

	// Forget the body velocities of the previous step. Bodies are not created during the step.
	for ( int i = 0; i < context->bodySnapshots.count; ++i )
	{
		context->bodySnapshotMap.data[context->bodySnapshots.data[i].bodyId] = B2_NULL_INDEX;
	}
	b2Array_Clear( context->bodySnapshots );

	// Bound of the body motion during the step for the collision queries
	context->movingBodyMargin = 0.0f;
	if ( world->particleSystems.count > 0 )
	{
		float timeStep = world->stepContext->dt;
		b2SolverSet* awakeSet = b2Array_Get( world->solverSets, b2_awakeSet );
		for ( int i = 0; i < awakeSet->bodySims.count; ++i )
		{
			const b2BodyState* state = awakeSet->bodyStates.data + i;
			const b2BodySim* sim = awakeSet->bodySims.data + i;
			float distance =
				timeStep * ( b2Length( state->linearVelocity ) + b2AbsFloat( state->angularVelocity ) * sim->maxExtent );
			context->movingBodyMargin = b2MaxFloat( context->movingBodyMargin, distance );
		}
	}

	int bodyCapacity = world->bodies.count;
	if ( context->bodySnapshotMap.count < bodyCapacity )
	{
		int oldCount = context->bodySnapshotMap.count;
		b2Array_Resize( context->bodySnapshotMap, bodyCapacity );
		for ( int i = oldCount; i < bodyCapacity; ++i )
		{
			context->bodySnapshotMap.data[i] = B2_NULL_INDEX;
		}
	}

	context->world = world;
	context->system = NULL;
	context->systemIndex = -1;
	context->stepTaskCount = 0;
	context->stepInlineSlotCount = 0;
	context->stepMaxSlotCount = 0;
	context->iteration = 0;
	context->stageIndex = 0;
	context->color = 0;
}

// Serial stages call this before a particle stage changes the velocity of a body. The first call of a
// world step keeps the velocity the body had before the particle phase, i.e. the velocity realised by
// the last rigid body solve.
void b2RecordParticleBodyVelocity( b2World* world, int bodyId, const b2BodyState* state )
{
	b2ParticleStepContext* context = &world->particleStepContext;
	B2_ASSERT( 0 <= bodyId && bodyId < context->bodySnapshotMap.count );
	if ( context->bodySnapshotMap.data[bodyId] != B2_NULL_INDEX )
	{
		return;
	}

	context->bodySnapshotMap.data[bodyId] = context->bodySnapshots.count;
	b2ParticleBodySnapshot snapshot = { bodyId, state->linearVelocity, state->angularVelocity };
	b2Array_Push( context->bodySnapshots, snapshot );
}

void b2DestroyParticleStepContext( b2ParticleStepContext* context )
{
	b2Array_Destroy( context->bodySnapshots );
	b2Array_Destroy( context->bodySnapshotMap );
	b2Free( context->slots, context->slotCapacity * sizeof( b2ParticleStageSlot ) );
	b2Free( context->blockStamps, context->blockStampCapacity * sizeof( b2AtomicInt ) );
	context->slots = NULL;
	context->slotCapacity = 0;
	context->blockStamps = NULL;
	context->blockStampCapacity = 0;
}

// Advance the particle phase. Stages one batch per particle system that needs simulation. Returns
// true when a batch was staged, false when all particle systems are done for this step.
bool b2AdvanceParticles( b2World* world )
{
	b2ParticleStepContext* context = &world->particleStepContext;

	// The batch of the previous system is complete
	if ( context->system != NULL )
	{
		B2_ASSERT( b2AtomicLoadInt( &context->stageSequence ) == B2_PARTICLE_DONE_SEQUENCE );
		b2EndParticleSystem( context->system );
		context->system = NULL;
	}

	int systemCapacity = world->particleSystems.count;
	for ( int systemIndex = context->systemIndex + 1; systemIndex < systemCapacity; ++systemIndex )
	{
		context->systemIndex = systemIndex;
		b2ParticleSystem* system = world->particleSystems.data + systemIndex;
		if ( system->id == B2_NULL_INDEX || b2BeginParticleSystem( world, context, system ) == false )
		{
			continue;
		}

		context->system = system;
		b2StageParticleSystem( world, context, system );
		return true;
	}

	context->systemIndex = systemCapacity;
	return false;
}
