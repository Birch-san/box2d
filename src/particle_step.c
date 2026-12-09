// SPDX-FileCopyrightText: 2026 Erin Catto
// SPDX-License-Identifier: MIT

#include "core.h"
#include "particle_system.h"
#include "physics_world.h"
#include "solver.h"
#include "task.h"

#include <string.h>

// The particle step is a hand-rolled coroutine driven by a stage table, because the pull-model task
// API returns one batch at a time. b2AdvanceParticles keeps a cursor (system, iteration, stage,
// colour). Serial stages run inline. Per strip stages stage one parallel-for over all strips. Colored
// stages stage one parallel-for over the even strips and, on the next call, one over the odd strips.
// Adding a solver pass is one function and one table row.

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
#define B2_STATIC_PRESSURE_STAGE( T )                                                                                    \
	static void b2ParticleStaticPressureStage##T( b2ParticleSystem* system, b2ParticleStepContext* context,             \
												  int stripStart, int stripEnd, int workerIndex )                     \
	{                                                                                                                    \
		B2_UNUSED( workerIndex );                                                                                        \
		b2ParticleStaticPressureIteration( system, context, stripStart, stripEnd, T );                                   \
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

// Parallel-for callback. Items are strips, or strips of one colour for colored stages.
static void b2ParticleStageTask( int startIndex, int endIndex, int workerIndex, void* context )
{
	b2TracyCZoneNC( particle_task, "Particle Stage", b2_colorDeepSkyBlue, true );

	b2ParticleStepContext* stepContext = context;
	b2ParticleSystem* system = stepContext->system;
	b2ParticleStageFcn* fcn = stepContext->activeFcn;

	if ( stepContext->activeColored == false )
	{
		fcn( system, stepContext, startIndex, endIndex, workerIndex );
	}
	else
	{
		int color = stepContext->activeColor;
		for ( int i = startIndex; i < endIndex; ++i )
		{
			int stripIndex = 2 * i + color;
			fcn( system, stepContext, stripIndex, stripIndex + 1, workerIndex );
		}
	}

	b2TracyCZoneEnd( particle_task );
}

// Returns true if the system needs simulation this step.
static bool b2BeginParticleSystem( b2World* world, b2ParticleStepContext* context, b2ParticleSystem* system )
{
	float timeStep = world->stepContext->dt;

	if ( system->paused || timeStep <= 0.0f || system->count == 0 )
	{
		// As LiquidFun, zombies are removed even when paused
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

void b2BeginParticles( b2World* world )
{
	b2ParticleStepContext* context = &world->particleStepContext;
	*context = (b2ParticleStepContext){ 0 };
	context->world = world;
	context->system = NULL;
	context->systemIndex = -1;
}

// Advance the particle coroutine. Returns true when a batch was staged, false when all particle
// systems are done for this step.
bool b2AdvanceParticles( b2World* world )
{
	b2ParticleStepContext* context = &world->particleStepContext;
	b2StepContext* stepContext = world->stepContext;

	for ( ;; )
	{
		if ( context->system == NULL )
		{
			// Find the next system
			int systemIndex = context->systemIndex + 1;
			int systemCapacity = world->particleSystems.count;
			while ( systemIndex < systemCapacity && world->particleSystems.data[systemIndex].id == B2_NULL_INDEX )
			{
				systemIndex += 1;
			}

			if ( systemIndex >= systemCapacity )
			{
				context->systemIndex = systemCapacity;
				return false;
			}

			context->systemIndex = systemIndex;
			b2ParticleSystem* system = world->particleSystems.data + systemIndex;
			if ( b2BeginParticleSystem( world, context, system ) == false )
			{
				continue;
			}

			context->system = system;
		}

		b2ParticleSystem* system = context->system;

		if ( context->stageIndex == B2_PARTICLE_STAGE_COUNT )
		{
			context->stageIndex = 0;
			context->iteration += 1;
			if ( context->iteration == system->def.iterationCount )
			{
				b2EndParticleSystem( system );
				context->system = NULL;
				continue;
			}
		}

		const b2ParticleStage* stage = b2_particleStages + context->stageIndex;
		if ( b2IsParticleStageActive( stage, system ) == false )
		{
			context->stageIndex += 1;
			continue;
		}

		int stripCount = system->strips.count;

		switch ( stage->kind )
		{
			case b2_particleStageSerial:
			{
				b2TracyCZoneNC( particle_serial, "Particle Serial", b2_colorDeepSkyBlue, true );
				stage->fcn( system, context, 0, stripCount, 0 );
				context->stageIndex += 1;
				b2TracyCZoneEnd( particle_serial );
			}
			break;

			case b2_particleStagePerStrip:
			{
				context->activeFcn = stage->fcn;
				context->activeColored = false;
				context->activeColor = 0;
				context->stageIndex += 1;
				b2StageParallelFor( world, b2_taskParticles, b2ParticleStageTask, stripCount, 1, context );
			}
			break;

			case b2_particleStageColored:
			{
				int color = context->color;
				int itemCount = color == 0 ? ( stripCount + 1 ) / 2 : stripCount / 2;
				context->activeFcn = stage->fcn;
				context->activeColored = true;
				context->activeColor = color;
				if ( color == 0 )
				{
					context->color = 1;
				}
				else
				{
					context->color = 0;
					context->stageIndex += 1;
				}

				b2StageParallelFor( world, b2_taskParticles, b2ParticleStageTask, itemCount, 1, context );
			}
			break;

			default:
				B2_ASSERT( false );
				context->stageIndex += 1;
				break;
		}

		if ( stepContext->batchTaskCount > 0 )
		{
			return true;
		}
	}
}
