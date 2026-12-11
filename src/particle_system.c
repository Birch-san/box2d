// SPDX-FileCopyrightText: 2026 Erin Catto
// SPDX-License-Identifier: MIT

#include "particle_system.h"

#include "core.h"
#include "physics_world.h"

#include "box2d/box2d.h"
#include "box2d/particle.h"

#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

static void b2RequestParticleStaticPressures( b2ParticleSystem* system );
static void b2RequestParticleAccumulations2( b2ParticleSystem* system );
static float b2ParticleSystem_ExpirationTimeToLifetimeInternal( const b2ParticleSystem* system, int expirationTime );

b2ParticleSystemDef b2DefaultParticleSystemDef( void )
{
	b2ParticleSystemDef def = { 0 };
	def.origin = b2Pos_zero;
	def.radius = 1.0f * b2_lengthUnitsPerMeter;
	def.density = 1.0f;
	def.gravityScale = 1.0f;
	def.pressureStrength = 0.05f;
	def.dampingStrength = 1.0f;
	def.elasticStrength = 0.25f;
	def.springStrength = 0.25f;
	def.viscousStrength = 0.25f;
	def.surfaceTensionPressureStrength = 0.2f;
	def.surfaceTensionNormalStrength = 0.2f;
	def.repulsiveStrength = 1.0f;
	def.powderStrength = 0.5f;
	def.ejectionStrength = 0.5f;
	def.staticPressureStrength = 0.2f;
	def.staticPressureRelaxation = 0.2f;
	def.staticPressureIterations = 8;
	def.colorMixingStrength = 0.5f;
	def.lifetimeGranularity = 1.0f / 60.0f;
	def.destroyByAge = true;
	def.maxCount = 0;
	def.strictContactCheck = false;
	def.gumStrength = 0.25f;
	def.gumBreakStretch = 2.5f;
	def.gumPlasticity = 2.0f;
	def.gumMaxBonds = 8;
	def.gumBondDistance = 1.1f;
	def.adhesionStrength = 200.0f;
	def.iterationCount = 1;
	def.filter = b2DefaultFilter();
	def.internalValue = B2_SECRET_COOKIE;
	return def;
}

b2ParticleDef b2DefaultParticleDef( void )
{
	b2ParticleDef def = { 0 };
	def.internalValue = B2_SECRET_COOKIE;
	return def;
}

float b2GetParticleStride( const b2ParticleSystem* system )
{
	return B2_PARTICLE_STRIDE * system->diameter;
}

float b2GetParticleMass( const b2ParticleSystem* system )
{
	float stride = b2GetParticleStride( system );
	return system->def.density * stride * stride;
}

float b2GetParticleInvMass( const b2ParticleSystem* system )
{
	// mass = density * stride^2, so we take the inverse of this.
	float inverseStride = system->inverseDiameter * ( 1.0f / B2_PARTICLE_STRIDE );
	return system->inverseDensity * inverseStride * inverseStride;
}

static void b2SetParticleRadius( b2ParticleSystem* system, float radius )
{
	system->def.radius = radius;
	system->diameter = 2.0f * radius;
	system->squaredDiameter = system->diameter * system->diameter;
	system->inverseDiameter = 1.0f / system->diameter;
}

static void b2SetParticleDensity( b2ParticleSystem* system, float density )
{
	system->def.density = density;
	system->inverseDensity = 1.0f / density;
}

void b2CreateParticleWorld( b2World* world )
{
	world->particleSystemIdPool = b2CreateIdPool();
	b2Array_Create( world->particleSystems );
	world->particleGroupIdPool = b2CreateIdPool();
	b2Array_Create( world->particleGroups );
	world->particleStepContext = (b2ParticleStepContext){ 0 };
}

static void b2FreeParticleBuffers( b2ParticleBuffers* buffers, int capacity )
{
	b2Free( buffers->positions, capacity * sizeof( b2Vec2 ) );
	b2Free( buffers->velocities, capacity * sizeof( b2Vec2 ) );
	b2Free( buffers->forces, capacity * sizeof( b2Vec2 ) );
	b2Free( buffers->flags, capacity * sizeof( uint32_t ) );
	b2Free( buffers->groupIndices, capacity * sizeof( int ) );
	if ( buffers->colors != NULL )
	{
		b2Free( buffers->colors, capacity * sizeof( b2ParticleColor ) );
	}
	if ( buffers->userData != NULL )
	{
		b2Free( buffers->userData, capacity * sizeof( void* ) );
	}
	if ( buffers->staticPressures != NULL )
	{
		b2Free( buffers->staticPressures, capacity * sizeof( float ) );
	}
	if ( buffers->depths != NULL )
	{
		b2Free( buffers->depths, capacity * sizeof( float ) );
	}
	if ( buffers->expirationTimes != NULL )
	{
		b2Free( buffers->expirationTimes, capacity * sizeof( int ) );
	}
	if ( buffers->handles != NULL )
	{
		b2Free( buffers->handles, capacity * sizeof( int ) );
	}
	*buffers = (b2ParticleBuffers){ 0 };
}

static void b2FreeParticleSystemData( b2ParticleSystem* system )
{
	int capacity = system->capacity;
	if ( capacity > 0 )
	{
		b2FreeParticleBuffers( &system->buffers, capacity );
		b2FreeParticleBuffers( &system->back, capacity );
		b2Free( system->keys, capacity * sizeof( uint32_t ) );
		b2Free( system->weights, capacity * sizeof( float ) );
		b2Free( system->accumulations, capacity * sizeof( float ) );
		system->keys = NULL;
		system->weights = NULL;
		system->accumulations = NULL;

		if ( system->accumulations2 != NULL )
		{
			b2Free( system->accumulations2, capacity * sizeof( b2Vec2 ) );
			system->accumulations2 = NULL;
		}
		if ( system->staticPressureScratch != NULL )
		{
			b2Free( system->staticPressureScratch, capacity * sizeof( float ) );
			system->staticPressureScratch = NULL;
		}
		if ( system->indexByExpirationTime != NULL )
		{
			b2Free( system->indexByExpirationTime, capacity * sizeof( int ) );
			system->indexByExpirationTime = NULL;
		}
	}

	b2FreeParticleQueryIndex( system );
	b2Array_Destroy( system->pairs );
	b2Array_Destroy( system->triads );
	b2Array_Destroy( system->gumBonds );
	b2Array_Destroy( system->pendingForces );
	b2Array_Destroy( system->handleIndices );
	b2Array_Destroy( system->remap );
	b2DestroyIdPool( &system->handlePool );

	for ( int i = 0; i < system->stripOutputs.count; ++i )
	{
		b2ParticleStripOutput* output = system->stripOutputs.data + i;
		b2Array_Destroy( output->contacts );
		b2Array_Destroy( output->bodyContacts );
		b2Array_Destroy( output->bodyContactBodies );
		b2Array_Destroy( output->candidates );
		b2Array_Destroy( output->impulses );
	}

	b2Array_Destroy( system->stripOutputs );
	b2Array_Destroy( system->rowStarts );
	b2Array_Destroy( system->strips );
	b2Array_Destroy( system->contacts );
	b2Array_Destroy( system->bodyContacts );
	b2Array_Destroy( system->bodyContactRefs );
	b2Array_Destroy( system->bodyContactImpulses );
	b2Array_Destroy( system->bodyRefs );
	b2Array_Destroy( system->bodyRefMap );
	b2Array_Destroy( system->groupIds );

	system->count = 0;
	system->capacity = 0;
}

void b2DestroyParticleWorld( b2World* world )
{
	for ( int i = 0; i < world->particleSystems.count; ++i )
	{
		b2ParticleSystem* system = world->particleSystems.data + i;
		if ( system->id != B2_NULL_INDEX )
		{
			b2FreeParticleSystemData( system );
		}
	}

	b2DestroyParticleStepContext( &world->particleStepContext );
	b2Array_Destroy( world->particleSystems );
	b2Array_Destroy( world->particleGroups );
	b2DestroyIdPool( &world->particleSystemIdPool );
	b2DestroyIdPool( &world->particleGroupIdPool );
}

int b2GetTotalParticleCount( b2World* world )
{
	int count = 0;
	for ( int i = 0; i < world->particleSystems.count; ++i )
	{
		b2ParticleSystem* system = world->particleSystems.data + i;
		if ( system->id != B2_NULL_INDEX )
		{
			count += system->count;
		}
	}
	return count;
}

static void* b2GrowParticleBuffer( void* buffer, int elementSize, int oldCapacity, int newCapacity )
{
	return b2GrowAlloc( buffer, (size_t)oldCapacity * elementSize, (size_t)newCapacity * elementSize );
}

static void b2GrowParticleBuffers( b2ParticleBuffers* buffers, int oldCapacity, int newCapacity )
{
	buffers->positions = b2GrowParticleBuffer( buffers->positions, sizeof( b2Vec2 ), oldCapacity, newCapacity );
	buffers->velocities = b2GrowParticleBuffer( buffers->velocities, sizeof( b2Vec2 ), oldCapacity, newCapacity );
	buffers->forces = b2GrowParticleBuffer( buffers->forces, sizeof( b2Vec2 ), oldCapacity, newCapacity );
	buffers->flags = b2GrowParticleBuffer( buffers->flags, sizeof( uint32_t ), oldCapacity, newCapacity );
	buffers->groupIndices = b2GrowParticleBuffer( buffers->groupIndices, sizeof( int ), oldCapacity, newCapacity );
	if ( buffers->colors != NULL )
	{
		buffers->colors = b2GrowParticleBuffer( buffers->colors, sizeof( b2ParticleColor ), oldCapacity, newCapacity );
	}
	if ( buffers->userData != NULL )
	{
		buffers->userData = b2GrowParticleBuffer( buffers->userData, sizeof( void* ), oldCapacity, newCapacity );
	}
	if ( buffers->staticPressures != NULL )
	{
		buffers->staticPressures =
			b2GrowParticleBuffer( buffers->staticPressures, sizeof( float ), oldCapacity, newCapacity );
	}
	if ( buffers->depths != NULL )
	{
		buffers->depths = b2GrowParticleBuffer( buffers->depths, sizeof( float ), oldCapacity, newCapacity );
	}
	if ( buffers->expirationTimes != NULL )
	{
		buffers->expirationTimes =
			b2GrowParticleBuffer( buffers->expirationTimes, sizeof( int ), oldCapacity, newCapacity );
	}
	if ( buffers->handles != NULL )
	{
		buffers->handles = b2GrowParticleBuffer( buffers->handles, sizeof( int ), oldCapacity, newCapacity );
	}
}

static void b2ReserveParticles( b2ParticleSystem* system, int capacity )
{
	if ( system->def.maxCount > 0 && capacity > system->def.maxCount )
	{
		capacity = system->def.maxCount;
	}

	int oldCapacity = system->capacity;
	if ( capacity <= oldCapacity )
	{
		return;
	}

	b2GrowParticleBuffers( &system->buffers, oldCapacity, capacity );
	b2GrowParticleBuffers( &system->back, oldCapacity, capacity );
	system->keys = b2GrowParticleBuffer( system->keys, sizeof( uint32_t ), oldCapacity, capacity );
	system->weights = b2GrowParticleBuffer( system->weights, sizeof( float ), oldCapacity, capacity );
	system->accumulations = b2GrowParticleBuffer( system->accumulations, sizeof( float ), oldCapacity, capacity );
	if ( system->accumulations2 != NULL )
	{
		system->accumulations2 =
			b2GrowParticleBuffer( system->accumulations2, sizeof( b2Vec2 ), oldCapacity, capacity );
	}
	if ( system->staticPressureScratch != NULL )
	{
		system->staticPressureScratch =
			b2GrowParticleBuffer( system->staticPressureScratch, sizeof( float ), oldCapacity, capacity );
	}
	if ( system->indexByExpirationTime != NULL )
	{
		system->indexByExpirationTime =
			b2GrowParticleBuffer( system->indexByExpirationTime, sizeof( int ), oldCapacity, capacity );
	}
	system->capacity = capacity;

	if ( oldCapacity == 0 )
	{
		// Buffers requested by flags before the first allocation
		if ( system->allParticleFlags & b2_tensileParticle )
		{
			b2RequestParticleAccumulations2( system );
		}

		if ( system->allParticleFlags & b2_staticPressureParticle )
		{
			b2RequestParticleStaticPressures( system );
		}

		if ( system->allGroupFlags & b2_solidParticleGroup )
		{
			b2RequestParticleDepths( system );
		}
	}
}

// Lazily allocate the color buffers, zero filled.
static void b2RequestParticleColors( b2ParticleSystem* system )
{
	if ( system->buffers.colors != NULL || system->capacity == 0 )
	{
		return;
	}

	int byteCount = system->capacity * (int)sizeof( b2ParticleColor );
	system->buffers.colors = b2Alloc( byteCount );
	system->back.colors = b2Alloc( byteCount );
	memset( system->buffers.colors, 0, byteCount );
	memset( system->back.colors, 0, byteCount );
}

// Lazily allocate the user data buffers, zero filled.
static void b2RequestParticleUserData( b2ParticleSystem* system )
{
	if ( system->buffers.userData != NULL || system->capacity == 0 )
	{
		return;
	}

	int byteCount = system->capacity * (int)sizeof( void* );
	system->buffers.userData = b2Alloc( byteCount );
	system->back.userData = b2Alloc( byteCount );
	memset( system->buffers.userData, 0, byteCount );
	memset( system->back.userData, 0, byteCount );
}

// Allocate a zero filled front and back buffer pair
static void b2RequestBufferPair( void** front, void** back, int elementSize, int capacity )
{
	int byteCount = capacity * elementSize;
	*front = b2Alloc( byteCount );
	*back = b2Alloc( byteCount );
	memset( *front, 0, byteCount );
	memset( *back, 0, byteCount );
}

static void b2RequestParticleStaticPressures( b2ParticleSystem* system )
{
	if ( system->buffers.staticPressures == NULL && system->capacity > 0 )
	{
		b2RequestBufferPair( (void**)&system->buffers.staticPressures, (void**)&system->back.staticPressures,
							 sizeof( float ), system->capacity );
	}

	if ( system->staticPressureScratch == NULL && system->capacity > 0 )
	{
		system->staticPressureScratch = b2Alloc( system->capacity * (int)sizeof( float ) );
		memset( system->staticPressureScratch, 0, system->capacity * sizeof( float ) );
	}
}

void b2RequestParticleDepths( b2ParticleSystem* system )
{
	if ( system->buffers.depths == NULL && system->capacity > 0 )
	{
		b2RequestBufferPair( (void**)&system->buffers.depths, (void**)&system->back.depths, sizeof( float ),
							 system->capacity );
	}
}

static void b2RequestParticleAccumulations2( b2ParticleSystem* system )
{
	if ( system->accumulations2 == NULL && system->capacity > 0 )
	{
		system->accumulations2 = b2Alloc( system->capacity * (int)sizeof( b2Vec2 ) );
		memset( system->accumulations2, 0, system->capacity * sizeof( b2Vec2 ) );
	}
}

static void b2RequestParticleHandles( b2ParticleSystem* system )
{
	if ( system->buffers.handles == NULL && system->capacity > 0 )
	{
		int byteCount = system->capacity * (int)sizeof( int );
		system->buffers.handles = b2Alloc( byteCount );
		system->back.handles = b2Alloc( byteCount );
		memset( system->buffers.handles, 0xFF, byteCount );
		memset( system->back.handles, 0xFF, byteCount );
	}
}

// Enable lifetime tracking, as LiquidFun RequestBuffer of the expiration time buffers. Existing
// particles get the expiration time 0: they are older than all particles created later.
void b2RequestParticleExpirationTimes( b2ParticleSystem* system )
{
	if ( system->buffers.expirationTimes != NULL || system->capacity == 0 )
	{
		return;
	}

	b2RequestBufferPair( (void**)&system->buffers.expirationTimes, (void**)&system->back.expirationTimes, sizeof( int ),
						 system->capacity );

	system->indexByExpirationTime = b2Alloc( system->capacity * (int)sizeof( int ) );
	for ( int i = 0; i < system->capacity; ++i )
	{
		system->indexByExpirationTime[i] = i;
	}
	system->expirationTimesRequireSorting = false;
}

b2ParticleSystemId b2CreateParticleSystem( b2WorldId worldId, const b2ParticleSystemDef* def )
{
	B2_CHECK_DEF( def );
	B2_CHECK_INPUT_RETURN( b2IsValidPos( def->origin ), b2_nullParticleSystemId );
	B2_CHECK_INPUT_RETURN( b2IsValidFloat( def->radius ) && def->radius > 0.0f, b2_nullParticleSystemId );
	B2_CHECK_INPUT_RETURN( b2IsValidFloat( def->density ) && def->density > 0.0f, b2_nullParticleSystemId );
	B2_CHECK_INPUT_RETURN( b2IsValidFloat( def->gravityScale ), b2_nullParticleSystemId );
	B2_CHECK_INPUT_RETURN( def->maxCount >= 0, b2_nullParticleSystemId );
	B2_CHECK_INPUT_RETURN( def->lifetimeGranularity > 0.0f, b2_nullParticleSystemId );
	B2_CHECK_INPUT_RETURN( b2IsValidFloat( def->gumStrength ) && b2IsValidFloat( def->gumBreakStretch ) &&
							   b2IsValidFloat( def->gumPlasticity ) && b2IsValidFloat( def->gumBondDistance ) &&
							   b2IsValidFloat( def->adhesionStrength ),
						   b2_nullParticleSystemId );

	b2World* world = b2GetWorldFromId( worldId );
	B2_ASSERT( world->locked == false );
	if ( world->locked )
	{
		return b2_nullParticleSystemId;
	}

	int id = b2AllocId( &world->particleSystemIdPool );
	if ( id == world->particleSystems.count )
	{
		b2Array_Push( world->particleSystems, (b2ParticleSystem){ 0 } );
	}
	else
	{
		B2_ASSERT( world->particleSystems.data[id].id == B2_NULL_INDEX );
	}

	b2ParticleSystem* system = b2Array_Get( world->particleSystems, id );
	uint16_t generation = system->generation;
	*system = (b2ParticleSystem){ 0 };
	system->id = id;
	system->generation = generation + 1;
	system->worldId = world->worldId;
	system->origin = def->origin;
	system->def = *def;
	system->def.iterationCount = b2MaxInt( 1, def->iterationCount );
	system->def.staticPressureIterations = b2MaxInt( 0, def->staticPressureIterations );
	system->def.gumMaxBonds = b2ClampInt( def->gumMaxBonds, 1, B2_PARTICLE_GUM_MAX_BONDS );
	system->userData = def->userData;
	system->handlePool = b2CreateIdPool();
	system->queryStamp = -1;
	b2SetParticleRadius( system, def->radius );
	b2SetParticleDensity( system, def->density );

	return (b2ParticleSystemId){ id + 1, world->worldId, system->generation };
}

b2ParticleSystem* b2GetParticleSystemFromId( b2ParticleSystemId systemId )
{
	B2_ASSERT( b2ParticleSystem_IsValid( systemId ) );
	b2World* world = b2GetWorld( systemId.world0 );
	return b2Array_Get( world->particleSystems, systemId.index1 - 1 );
}

// Get the system for a mutating call. NULL if the world is locked.
b2ParticleSystem* b2GetUnlockedParticleSystem( b2ParticleSystemId systemId, b2World** worldOut )
{
	B2_ASSERT( b2ParticleSystem_IsValid( systemId ) );
	b2World* world = b2GetWorldLocked( systemId.world0 );
	if ( world == NULL )
	{
		return NULL;
	}

	*worldOut = world;
	return b2Array_Get( world->particleSystems, systemId.index1 - 1 );
}

void b2DestroyParticleSystem( b2ParticleSystemId systemId )
{
	b2World* world = NULL;
	b2ParticleSystem* system = b2GetUnlockedParticleSystem( systemId, &world );
	if ( system == NULL )
	{
		return;
	}

	// Free the groups
	for ( int i = 0; i < system->groupIds.count; ++i )
	{
		int groupId = system->groupIds.data[i];
		b2ParticleGroup* group = b2Array_Get( world->particleGroups, groupId );
		group->id = B2_NULL_INDEX;
		b2FreeId( &world->particleGroupIdPool, groupId );
	}

	b2FreeParticleSystemData( system );

	int id = system->id;
	system->id = B2_NULL_INDEX;
	b2FreeId( &world->particleSystemIdPool, id );
}

bool b2ParticleSystem_IsValid( b2ParticleSystemId id )
{
	b2World* world = b2TryGetWorld( id.world0 );
	if ( world == NULL || world->inUse == false || world->worldId != id.world0 )
	{
		return false;
	}

	int systemId = id.index1 - 1;
	if ( systemId < 0 || world->particleSystems.count <= systemId )
	{
		return false;
	}

	b2ParticleSystem* system = world->particleSystems.data + systemId;
	if ( system->id == B2_NULL_INDEX )
	{
		return false;
	}

	B2_ASSERT( system->id == systemId );
	return id.generation == system->generation;
}

b2WorldId b2ParticleSystem_GetWorld( b2ParticleSystemId systemId )
{
	b2World* world = b2GetWorld( systemId.world0 );
	return (b2WorldId){ (uint16_t)( systemId.world0 + 1 ), world->generation };
}

b2Pos b2ParticleSystem_GetOrigin( b2ParticleSystemId systemId )
{
	b2ParticleSystem* system = b2GetParticleSystemFromId( systemId );
	return system->origin;
}

void b2ParticleSystem_SetPaused( b2ParticleSystemId systemId, bool paused )
{
	b2World* world = NULL;
	b2ParticleSystem* system = b2GetUnlockedParticleSystem( systemId, &world );
	if ( system == NULL )
	{
		return;
	}
	system->paused = paused;
}

bool b2ParticleSystem_IsPaused( b2ParticleSystemId systemId )
{
	b2ParticleSystem* system = b2GetParticleSystemFromId( systemId );
	return system->paused;
}

void b2ParticleSystem_SetRadius( b2ParticleSystemId systemId, float radius )
{
	B2_CHECK_INPUT( b2IsValidFloat( radius ) && radius > 0.0f );
	b2World* world = NULL;
	b2ParticleSystem* system = b2GetUnlockedParticleSystem( systemId, &world );
	if ( system == NULL )
	{
		return;
	}
	b2SetParticleRadius( system, radius );
}

float b2ParticleSystem_GetRadius( b2ParticleSystemId systemId )
{
	b2ParticleSystem* system = b2GetParticleSystemFromId( systemId );
	return system->def.radius;
}

void b2ParticleSystem_SetDensity( b2ParticleSystemId systemId, float density )
{
	B2_CHECK_INPUT( b2IsValidFloat( density ) && density > 0.0f );
	b2World* world = NULL;
	b2ParticleSystem* system = b2GetUnlockedParticleSystem( systemId, &world );
	if ( system == NULL )
	{
		return;
	}
	b2SetParticleDensity( system, density );
	system->stamp += 1;
}

float b2ParticleSystem_GetDensity( b2ParticleSystemId systemId )
{
	b2ParticleSystem* system = b2GetParticleSystemFromId( systemId );
	return system->def.density;
}

void b2ParticleSystem_SetGravityScale( b2ParticleSystemId systemId, float gravityScale )
{
	B2_CHECK_INPUT( b2IsValidFloat( gravityScale ) );
	b2World* world = NULL;
	b2ParticleSystem* system = b2GetUnlockedParticleSystem( systemId, &world );
	if ( system == NULL )
	{
		return;
	}
	system->def.gravityScale = gravityScale;
}

float b2ParticleSystem_GetGravityScale( b2ParticleSystemId systemId )
{
	b2ParticleSystem* system = b2GetParticleSystemFromId( systemId );
	return system->def.gravityScale;
}

void b2ParticleSystem_SetPressureStrength( b2ParticleSystemId systemId, float strength )
{
	B2_CHECK_INPUT( b2IsValidFloat( strength ) );
	b2World* world = NULL;
	b2ParticleSystem* system = b2GetUnlockedParticleSystem( systemId, &world );
	if ( system == NULL )
	{
		return;
	}
	system->def.pressureStrength = strength;
}

float b2ParticleSystem_GetPressureStrength( b2ParticleSystemId systemId )
{
	b2ParticleSystem* system = b2GetParticleSystemFromId( systemId );
	return system->def.pressureStrength;
}

void b2ParticleSystem_SetDampingStrength( b2ParticleSystemId systemId, float strength )
{
	B2_CHECK_INPUT( b2IsValidFloat( strength ) );
	b2World* world = NULL;
	b2ParticleSystem* system = b2GetUnlockedParticleSystem( systemId, &world );
	if ( system == NULL )
	{
		return;
	}
	system->def.dampingStrength = strength;
}

float b2ParticleSystem_GetDampingStrength( b2ParticleSystemId systemId )
{
	b2ParticleSystem* system = b2GetParticleSystemFromId( systemId );
	return system->def.dampingStrength;
}

void b2ParticleSystem_SetIterationCount( b2ParticleSystemId systemId, int iterationCount )
{
	b2World* world = NULL;
	b2ParticleSystem* system = b2GetUnlockedParticleSystem( systemId, &world );
	if ( system == NULL )
	{
		return;
	}
	system->def.iterationCount = b2MaxInt( 1, iterationCount );
}

int b2ParticleSystem_GetIterationCount( b2ParticleSystemId systemId )
{
	b2ParticleSystem* system = b2GetParticleSystemFromId( systemId );
	return system->def.iterationCount;
}

void b2ParticleSystem_SetMaxParticleCount( b2ParticleSystemId systemId, int count )
{
	B2_CHECK_INPUT( count >= 0 );
	b2World* world = NULL;
	b2ParticleSystem* system = b2GetUnlockedParticleSystem( systemId, &world );
	if ( system == NULL )
	{
		return;
	}

	// As LiquidFun, the count may not be reduced below the current particle count
	B2_ASSERT( count == 0 || system->count <= count );
	system->def.maxCount = count;

	// The oldest particles are destroyed when the system is full
	if ( count > 0 && system->def.destroyByAge )
	{
		b2RequestParticleExpirationTimes( system );
	}
}

int b2ParticleSystem_GetMaxParticleCount( b2ParticleSystemId systemId )
{
	b2ParticleSystem* system = b2GetParticleSystemFromId( systemId );
	return system->def.maxCount;
}

void b2ParticleSystem_SetFilter( b2ParticleSystemId systemId, b2Filter filter )
{
	b2World* world = NULL;
	b2ParticleSystem* system = b2GetUnlockedParticleSystem( systemId, &world );
	if ( system == NULL )
	{
		return;
	}
	system->def.filter = filter;
}

b2Filter b2ParticleSystem_GetFilter( b2ParticleSystemId systemId )
{
	b2ParticleSystem* system = b2GetParticleSystemFromId( systemId );
	return system->def.filter;
}

void b2ParticleSystem_SetUserData( b2ParticleSystemId systemId, void* userData )
{
	b2ParticleSystem* system = b2GetParticleSystemFromId( systemId );
	system->userData = userData;
}

void* b2ParticleSystem_GetUserData( b2ParticleSystemId systemId )
{
	b2ParticleSystem* system = b2GetParticleSystemFromId( systemId );
	return system->userData;
}

// As LiquidFun SetParticleFlags
void b2SetParticleFlagsInternal( b2ParticleSystem* system, int index, uint32_t newFlags )
{
	uint32_t* oldFlags = system->buffers.flags + index;
	if ( *oldFlags & ~newFlags )
	{
		// If any flags might be removed
		system->needsUpdateAllParticleFlags = true;
	}

	if ( ~system->allParticleFlags & newFlags )
	{
		// If any flags were added
		if ( newFlags & b2_tensileParticle )
		{
			b2RequestParticleAccumulations2( system );
		}

		if ( newFlags & b2_colorMixingParticle )
		{
			b2RequestParticleColors( system );
		}

		// LiquidFun requests this buffer in SolveStaticPressure. Stages do not allocate.
		if ( newFlags & b2_staticPressureParticle )
		{
			b2RequestParticleStaticPressures( system );
		}

		system->allParticleFlags |= newFlags;
	}

	*oldFlags = newFlags;
}

// As LiquidFun SetGroupFlags
void b2SetGroupFlagsInternal( b2ParticleSystem* system, b2ParticleGroup* group, uint32_t newFlags )
{
	uint32_t oldFlags = group->groupFlags;
	if ( ( oldFlags ^ newFlags ) & b2_solidParticleGroup )
	{
		// If the b2_solidParticleGroup flag changed schedule depth update.
		newFlags |= b2_particleGroupNeedsUpdateDepth;
	}

	if ( oldFlags & ~newFlags )
	{
		// If any flags might be removed
		system->needsUpdateAllGroupFlags = true;
	}

	if ( ~system->allGroupFlags & newFlags )
	{
		// If any flags were added
		if ( newFlags & b2_solidParticleGroup )
		{
			b2RequestParticleDepths( system );
		}

		system->allGroupFlags |= newFlags;
	}

	group->groupFlags = newFlags;
}

void b2UpdateAllParticleFlags( b2ParticleSystem* system )
{
	uint32_t allFlags = 0;
	const uint32_t* flags = system->buffers.flags;
	int count = system->count;
	for ( int i = 0; i < count; ++i )
	{
		allFlags |= flags[i];
	}

	system->allParticleFlags = allFlags;
	system->needsUpdateAllParticleFlags = false;
}

void b2UpdateAllGroupFlags( b2World* world, b2ParticleSystem* system )
{
	uint32_t allFlags = 0;
	for ( int i = 0; i < system->groupIds.count; ++i )
	{
		b2ParticleGroup* group = b2Array_Get( world->particleGroups, system->groupIds.data[i] );
		allFlags |= group->groupFlags;
	}

	system->allGroupFlags = allFlags;
	system->needsUpdateAllGroupFlags = false;
}

static bool b2IsZeroColor( b2ParticleColor color )
{
	return color.r == 0 && color.g == 0 && color.b == 0 && color.a == 0;
}

// As LiquidFun CreateParticle. Particles are appended, so existing indices stay valid unless the system
// is full and the oldest particle is destroyed, which compacts the particles as LiquidFun.
int b2CreateParticleInternal( b2World* world, b2ParticleSystem* system, const b2ParticleDef* def, int groupIndex )
{
	if ( system->count >= system->capacity )
	{
		// Double the particle capacity.
		int capacity = system->count > 0 ? 2 * system->count : B2_MIN_PARTICLE_BUFFER_CAPACITY;
		b2ReserveParticles( system, capacity );
	}

	bool finiteLifetime = def->lifetime > 0.0f;
	if ( finiteLifetime || ( system->def.destroyByAge && system->def.maxCount > 0 ) )
	{
		b2RequestParticleExpirationTimes( system );
	}

	if ( system->count >= system->capacity )
	{
		// If the oldest particle should be destroyed...
		if ( system->def.destroyByAge && system->count > 0 )
		{
			b2DestroyOldestParticleInternal( system, 0 );

			// Need to destroy this particle *now* so that it's possible to create a new particle.
			b2RemoveZombieParticles( world, system );
		}
		else
		{
			return B2_NULL_INDEX;
		}
	}

	int index = system->count;
	system->count += 1;

	b2ParticleBuffers* buffers = &system->buffers;
	buffers->flags[index] = 0;
	buffers->positions[index] = def->position;
	buffers->velocities[index] = def->velocity;
	buffers->forces[index] = b2Vec2_zero;
	system->weights[index] = 0.0f;
	system->accumulations[index] = 0.0f;

	if ( buffers->staticPressures != NULL )
	{
		buffers->staticPressures[index] = 0.0f;
	}

	if ( buffers->depths != NULL )
	{
		buffers->depths[index] = 0.0f;
	}

	if ( buffers->colors != NULL || b2IsZeroColor( def->color ) == false )
	{
		b2RequestParticleColors( system );
		buffers->colors[index] = def->color;
	}

	if ( buffers->userData != NULL || def->userData != NULL )
	{
		b2RequestParticleUserData( system );
		buffers->userData[index] = def->userData;
	}

	if ( buffers->handles != NULL )
	{
		buffers->handles[index] = B2_NULL_INDEX;
	}

	// If particle lifetimes are enabled or the lifetime is set in the particle definition, initialize
	// the lifetime.
	if ( buffers->expirationTimes != NULL )
	{
		float lifetime =
			finiteLifetime
				? def->lifetime
				: b2ParticleSystem_ExpirationTimeToLifetimeInternal( system, -b2GetQuantizedTimeElapsed( system ) );
		b2SetParticleLifetimeInternal( system, index, lifetime );

		// Add a reference to the newly added particle to the end of the queue.
		system->indexByExpirationTime[index] = index;
	}

	buffers->groupIndices[index] = groupIndex;
	if ( groupIndex != B2_NULL_INDEX )
	{
		b2ParticleGroup* group = b2Array_Get( world->particleGroups, groupIndex );
		B2_ASSERT( group->systemId == system->id );
		group->count += 1;
	}

	b2SetParticleFlagsInternal( system, index, def->flags );
	system->stamp += 1;
	return index;
}

int b2ParticleSystem_CreateParticle( b2ParticleSystemId systemId, const b2ParticleDef* def )
{
	B2_CHECK_DEF( def );
	B2_CHECK_INPUT_RETURN( b2IsValidVec2( def->position ), B2_NULL_INDEX );
	B2_CHECK_INPUT_RETURN( b2IsValidVec2( def->velocity ), B2_NULL_INDEX );

	b2World* world = NULL;
	b2ParticleSystem* system = b2GetUnlockedParticleSystem( systemId, &world );
	if ( system == NULL )
	{
		return B2_NULL_INDEX;
	}

	int groupIndex = B2_NULL_INDEX;
	if ( B2_IS_NON_NULL( def->groupId ) )
	{
		b2ParticleGroup* group = b2GetParticleGroupFromId( def->groupId );
		B2_ASSERT( group->systemId == system->id );
		groupIndex = group->id;
	}

	return b2CreateParticleInternal( world, system, def, groupIndex );
}

void b2ParticleSystem_DestroyParticle( b2ParticleSystemId systemId, int index )
{
	b2World* world = NULL;
	b2ParticleSystem* system = b2GetUnlockedParticleSystem( systemId, &world );
	if ( system == NULL )
	{
		return;
	}

	B2_CHECK_INPUT( 0 <= index && index < system->count );
	b2SetParticleFlagsInternal( system, index, system->buffers.flags[index] | b2_zombieParticle );
}

int b2ParticleSystem_GetParticleCount( b2ParticleSystemId systemId )
{
	b2ParticleSystem* system = b2GetParticleSystemFromId( systemId );
	return system->count;
}

void b2ParticleSystem_SetParticleFlags( b2ParticleSystemId systemId, int index, uint32_t flags )
{
	b2World* world = NULL;
	b2ParticleSystem* system = b2GetUnlockedParticleSystem( systemId, &world );
	if ( system == NULL )
	{
		return;
	}

	B2_CHECK_INPUT( 0 <= index && index < system->count );
	b2SetParticleFlagsInternal( system, index, flags );
}

uint32_t b2ParticleSystem_GetParticleFlags( b2ParticleSystemId systemId, int index )
{
	b2ParticleSystem* system = b2GetParticleSystemFromId( systemId );
	B2_CHECK_INPUT_RETURN( 0 <= index && index < system->count, 0 );
	return system->buffers.flags[index];
}

b2ParticleGroupId b2ParticleSystem_GetParticleGroup( b2ParticleSystemId systemId, int index )
{
	b2ParticleSystem* system = b2GetParticleSystemFromId( systemId );
	B2_CHECK_INPUT_RETURN( 0 <= index && index < system->count, b2_nullParticleGroupId );
	int groupIndex = system->buffers.groupIndices[index];
	if ( groupIndex == B2_NULL_INDEX )
	{
		return b2_nullParticleGroupId;
	}

	b2World* world = b2GetWorld( systemId.world0 );
	b2ParticleGroup* group = b2Array_Get( world->particleGroups, groupIndex );
	return (b2ParticleGroupId){ groupIndex + 1, systemId.world0, group->generation };
}

static bool b2IsSignificantForce( b2Vec2 force )
{
	return force.x != 0.0f || force.y != 0.0f;
}

static bool b2ForceCanBeApplied( uint32_t flags )
{
	return ( flags & b2_wallParticle ) == 0;
}

// As LiquidFun ParticleApplyForce
void b2ParticleSystem_ApplyForce( b2ParticleSystemId systemId, int index, b2Vec2 force )
{
	B2_CHECK_INPUT( b2IsValidVec2( force ) );
	b2World* world = NULL;
	b2ParticleSystem* system = b2GetUnlockedParticleSystem( systemId, &world );
	if ( system == NULL )
	{
		return;
	}

	B2_CHECK_INPUT( 0 <= index && index < system->count );
	if ( b2IsSignificantForce( force ) && b2ForceCanBeApplied( system->buffers.flags[index] ) )
	{
		system->buffers.forces[index] = b2Add( system->buffers.forces[index], force );
		system->hasForce = true;
	}
}

// As LiquidFun ApplyForce
void b2ParticleSystem_ApplyForceRange( b2ParticleSystemId systemId, int firstIndex, int lastIndex, b2Vec2 force )
{
	B2_CHECK_INPUT( b2IsValidVec2( force ) );
	b2World* world = NULL;
	b2ParticleSystem* system = b2GetUnlockedParticleSystem( systemId, &world );
	if ( system == NULL )
	{
		return;
	}

	B2_CHECK_INPUT( 0 <= firstIndex && firstIndex < lastIndex && lastIndex <= system->count );

	// Distribute the force over all the particles.
	b2Vec2 distributedForce = b2MulSV( 1.0f / (float)( lastIndex - firstIndex ), force );
	if ( b2IsSignificantForce( distributedForce ) == false )
	{
		return;
	}

	for ( int i = firstIndex; i < lastIndex; ++i )
	{
		// LiquidFun asserts here, wall particles are skipped instead
		if ( b2ForceCanBeApplied( system->buffers.flags[i] ) )
		{
			system->buffers.forces[i] = b2Add( system->buffers.forces[i], distributedForce );
		}
	}

	system->hasForce = true;
}

// As LiquidFun ApplyLinearImpulse
void b2ParticleSystem_ApplyLinearImpulseRange( b2ParticleSystemId systemId, int firstIndex, int lastIndex,
											   b2Vec2 impulse )
{
	B2_CHECK_INPUT( b2IsValidVec2( impulse ) );
	b2World* world = NULL;
	b2ParticleSystem* system = b2GetUnlockedParticleSystem( systemId, &world );
	if ( system == NULL )
	{
		return;
	}

	B2_CHECK_INPUT( 0 <= firstIndex && firstIndex < lastIndex && lastIndex <= system->count );

	float numParticles = (float)( lastIndex - firstIndex );
	float totalMass = numParticles * b2GetParticleMass( system );
	b2Vec2 velocityDelta = b2MulSV( 1.0f / totalMass, impulse );
	for ( int i = firstIndex; i < lastIndex; ++i )
	{
		system->buffers.velocities[i] = b2Add( system->buffers.velocities[i], velocityDelta );
	}

	system->stamp += 1;
}

void b2ParticleSystem_ApplyLinearImpulse( b2ParticleSystemId systemId, int index, b2Vec2 impulse )
{
	b2ParticleSystem_ApplyLinearImpulseRange( systemId, index, index + 1, impulse );
}

const b2Vec2* b2ParticleSystem_GetPositions( b2ParticleSystemId systemId )
{
	b2ParticleSystem* system = b2GetParticleSystemFromId( systemId );
	return system->buffers.positions;
}

const b2Vec2* b2ParticleSystem_GetVelocities( b2ParticleSystemId systemId )
{
	b2ParticleSystem* system = b2GetParticleSystemFromId( systemId );
	return system->buffers.velocities;
}

// The caller may modify the positions, which invalidates the group aggregates and the query index
b2Vec2* b2ParticleSystem_GetMutablePositions( b2ParticleSystemId systemId )
{
	b2World* world = NULL;
	b2ParticleSystem* system = b2GetUnlockedParticleSystem( systemId, &world );
	if ( system == NULL )
	{
		return NULL;
	}
	system->stamp += 1;
	return system->buffers.positions;
}

// The caller may modify the velocities, which invalidates the group aggregates
b2Vec2* b2ParticleSystem_GetMutableVelocities( b2ParticleSystemId systemId )
{
	b2World* world = NULL;
	b2ParticleSystem* system = b2GetUnlockedParticleSystem( systemId, &world );
	if ( system == NULL )
	{
		return NULL;
	}
	system->stamp += 1;
	return system->buffers.velocities;
}

b2ParticleColor* b2ParticleSystem_GetColors( b2ParticleSystemId systemId )
{
	b2ParticleSystem* system = b2GetParticleSystemFromId( systemId );
	b2RequestParticleColors( system );
	return system->buffers.colors;
}

const uint32_t* b2ParticleSystem_GetFlags( b2ParticleSystemId systemId )
{
	b2ParticleSystem* system = b2GetParticleSystemFromId( systemId );
	return system->buffers.flags;
}

const float* b2ParticleSystem_GetWeights( b2ParticleSystemId systemId )
{
	b2ParticleSystem* system = b2GetParticleSystemFromId( systemId );
	return system->weights;
}

void** b2ParticleSystem_GetParticleUserData( b2ParticleSystemId systemId )
{
	b2ParticleSystem* system = b2GetParticleSystemFromId( systemId );
	b2RequestParticleUserData( system );
	return system->buffers.userData;
}

const int* b2ParticleSystem_GetGroupIndices( b2ParticleSystemId systemId )
{
	b2ParticleSystem* system = b2GetParticleSystemFromId( systemId );
	return system->buffers.groupIndices;
}

const b2ParticleContact* b2ParticleSystem_GetContacts( b2ParticleSystemId systemId )
{
	b2ParticleSystem* system = b2GetParticleSystemFromId( systemId );
	return system->contacts.data;
}

int b2ParticleSystem_GetContactCount( b2ParticleSystemId systemId )
{
	b2ParticleSystem* system = b2GetParticleSystemFromId( systemId );
	return system->contacts.count;
}

const b2ParticleBodyContact* b2ParticleSystem_GetBodyContacts( b2ParticleSystemId systemId )
{
	b2ParticleSystem* system = b2GetParticleSystemFromId( systemId );
	return system->bodyContacts.data;
}

int b2ParticleSystem_GetBodyContactCount( b2ParticleSystemId systemId )
{
	b2ParticleSystem* system = b2GetParticleSystemFromId( systemId );
	return system->bodyContacts.count;
}

b2AABB b2ParticleSystem_ComputeAABB( b2ParticleSystemId systemId )
{
	b2ParticleSystem* system = b2GetParticleSystemFromId( systemId );
	int count = system->count;
	if ( count == 0 )
	{
		return (b2AABB){ b2Vec2_zero, b2Vec2_zero };
	}

	b2AABB aabb = b2MakeAABB( system->buffers.positions, count, system->def.radius );
	return aabb;
}

// As LiquidFun SolveZombie. Compaction preserves the relative order of the surviving particles.
void b2RemoveZombieParticles( b2World* world, b2ParticleSystem* system )
{
	b2ParticleBuffers* p = &system->buffers;
	int count = system->count;
	int newCount = 0;
	uint32_t allParticleFlags = 0;
	bool hasForce = system->hasForce;

	// Map from old to new particle index, B2_NULL_INDEX for removed particles
	b2Array_Resize( system->remap, count );
	int* newIndices = system->remap.data;

	for ( int i = 0; i < count; ++i )
	{
		uint32_t flags = p->flags[i];
		if ( flags & b2_zombieParticle )
		{
			int groupIndex = p->groupIndices[i];
			if ( groupIndex != B2_NULL_INDEX )
			{
				b2ParticleGroup* group = b2Array_Get( world->particleGroups, groupIndex );
				group->count -= 1;
				B2_ASSERT( group->count >= 0 );

				if ( group->groupFlags & b2_solidParticleGroup )
				{
					b2SetGroupFlagsInternal( system, group, group->groupFlags | b2_particleGroupNeedsUpdateDepth );
				}
			}

			// The handle of a destroyed particle refers to no particle until it is released
			if ( p->handles != NULL && p->handles[i] != B2_NULL_INDEX )
			{
				system->handleIndices.data[p->handles[i]] = B2_NULL_INDEX;
			}

			newIndices[i] = B2_NULL_INDEX;
			continue;
		}

		newIndices[i] = newCount;

		if ( i != newCount )
		{
			p->flags[newCount] = flags;
			p->positions[newCount] = p->positions[i];
			p->velocities[newCount] = p->velocities[i];
			p->groupIndices[newCount] = p->groupIndices[i];
			if ( hasForce )
			{
				p->forces[newCount] = p->forces[i];
			}
			if ( p->colors != NULL )
			{
				p->colors[newCount] = p->colors[i];
			}
			if ( p->userData != NULL )
			{
				p->userData[newCount] = p->userData[i];
			}
			if ( p->staticPressures != NULL )
			{
				p->staticPressures[newCount] = p->staticPressures[i];
			}
			if ( p->depths != NULL )
			{
				p->depths[newCount] = p->depths[i];
			}
			if ( p->expirationTimes != NULL )
			{
				p->expirationTimes[newCount] = p->expirationTimes[i];
			}
			if ( p->handles != NULL )
			{
				p->handles[newCount] = p->handles[i];
			}
		}

		newCount += 1;
		allParticleFlags |= flags;
	}

	system->count = newCount;
	system->allParticleFlags = allParticleFlags;
	system->needsUpdateAllParticleFlags = false;

	// Pairs, triads, handles, the expiration time order and pending forces
	b2RemapParticlesAfterCompaction( system, newIndices, count );

	// Particle indices changed, the contacts of the last step are stale
	b2Array_Clear( system->contacts );
	b2Array_Clear( system->bodyContacts );

	// Destroy groups with no particles. Iterate backward because destruction swap-removes.
	for ( int i = system->groupIds.count - 1; i >= 0; --i )
	{
		b2ParticleGroup* group = b2Array_Get( world->particleGroups, system->groupIds.data[i] );
		uint32_t keep = b2_particleGroupCanBeEmpty | b2_particleGroupBeingCreated;
		if ( group->count == 0 && ( group->groupFlags & keep ) == 0 )
		{
			b2DestroyParticleGroupInternal( world, system, group );
		}
	}

	system->stamp += 1;
}

static b2HexColor b2MakeParticleHexColor( b2ParticleColor c )
{
	return (b2HexColor)( ( (uint32_t)c.r << 16 ) | ( (uint32_t)c.g << 8 ) | (uint32_t)c.b );
}

void b2DrawParticleSystems( b2World* world, b2DebugDraw* draw )
{
	for ( int i = 0; i < world->particleSystems.count; ++i )
	{
		b2ParticleSystem* system = world->particleSystems.data + i;
		if ( system->id == B2_NULL_INDEX || system->count == 0 )
		{
			continue;
		}

		const b2Vec2* positions = system->buffers.positions;
		const b2ParticleColor* colors = system->buffers.colors;
		int count = system->count;

		if ( draw->DrawParticlesFcn != NULL )
		{
			draw->DrawParticlesFcn( positions, system->origin, system->def.radius, colors, count, draw->context );
			continue;
		}

		b2AABB bounds = draw->drawingBounds;
		for ( int j = 0; j < count; ++j )
		{
			b2Pos p = b2OffsetPos( system->origin, positions[j] );
			if ( p.x < bounds.lowerBound.x || bounds.upperBound.x < p.x || p.y < bounds.lowerBound.y ||
				 bounds.upperBound.y < p.y )
			{
				continue;
			}

			b2HexColor color = colors != NULL ? b2MakeParticleHexColor( colors[j] ) : b2_colorBox2DBlue;
			draw->DrawPointFcn( p, 5.0f, color, draw->context );
		}
	}
}

// M2: tuning values, lifetimes, handles and other LiquidFun getters and setters

#define B2_PARTICLE_FLOAT_PROPERTY( NAME, FIELD )                                                                      \
	void b2ParticleSystem_Set##NAME( b2ParticleSystemId systemId, float value )                                        \
	{                                                                                                                  \
		B2_CHECK_INPUT( b2IsValidFloat( value ) );                                                                     \
		b2World* world = NULL;                                                                                         \
		b2ParticleSystem* system = b2GetUnlockedParticleSystem( systemId, &world );                                    \
		if ( system == NULL )                                                                                          \
		{                                                                                                              \
			return;                                                                                                    \
		}                                                                                                              \
		system->def.FIELD = value;                                                                                     \
	}                                                                                                                  \
	float b2ParticleSystem_Get##NAME( b2ParticleSystemId systemId )                                                    \
	{                                                                                                                  \
		b2ParticleSystem* system = b2GetParticleSystemFromId( systemId );                                              \
		return system->def.FIELD;                                                                                      \
	}

B2_PARTICLE_FLOAT_PROPERTY( ElasticStrength, elasticStrength )
B2_PARTICLE_FLOAT_PROPERTY( SpringStrength, springStrength )
B2_PARTICLE_FLOAT_PROPERTY( ViscousStrength, viscousStrength )
B2_PARTICLE_FLOAT_PROPERTY( SurfaceTensionPressureStrength, surfaceTensionPressureStrength )
B2_PARTICLE_FLOAT_PROPERTY( SurfaceTensionNormalStrength, surfaceTensionNormalStrength )
B2_PARTICLE_FLOAT_PROPERTY( RepulsiveStrength, repulsiveStrength )
B2_PARTICLE_FLOAT_PROPERTY( PowderStrength, powderStrength )
B2_PARTICLE_FLOAT_PROPERTY( EjectionStrength, ejectionStrength )
B2_PARTICLE_FLOAT_PROPERTY( StaticPressureStrength, staticPressureStrength )
B2_PARTICLE_FLOAT_PROPERTY( StaticPressureRelaxation, staticPressureRelaxation )
B2_PARTICLE_FLOAT_PROPERTY( ColorMixingStrength, colorMixingStrength )
B2_PARTICLE_FLOAT_PROPERTY( GumStrength, gumStrength )
B2_PARTICLE_FLOAT_PROPERTY( GumBreakStretch, gumBreakStretch )
B2_PARTICLE_FLOAT_PROPERTY( GumPlasticity, gumPlasticity )
B2_PARTICLE_FLOAT_PROPERTY( GumBondDistance, gumBondDistance )
B2_PARTICLE_FLOAT_PROPERTY( AdhesionStrength, adhesionStrength )

#undef B2_PARTICLE_FLOAT_PROPERTY

void b2ParticleSystem_SetGumMaxBonds( b2ParticleSystemId systemId, int count )
{
	b2World* world = NULL;
	b2ParticleSystem* system = b2GetUnlockedParticleSystem( systemId, &world );
	if ( system == NULL )
	{
		return;
	}
	system->def.gumMaxBonds = b2ClampInt( count, 1, B2_PARTICLE_GUM_MAX_BONDS );
}

int b2ParticleSystem_GetGumMaxBonds( b2ParticleSystemId systemId )
{
	b2ParticleSystem* system = b2GetParticleSystemFromId( systemId );
	return system->def.gumMaxBonds;
}

void b2ParticleSystem_SetStaticPressureIterations( b2ParticleSystemId systemId, int iterations )
{
	b2World* world = NULL;
	b2ParticleSystem* system = b2GetUnlockedParticleSystem( systemId, &world );
	if ( system == NULL )
	{
		return;
	}
	system->def.staticPressureIterations = b2MaxInt( 0, iterations );
}

int b2ParticleSystem_GetStaticPressureIterations( b2ParticleSystemId systemId )
{
	b2ParticleSystem* system = b2GetParticleSystemFromId( systemId );
	return system->def.staticPressureIterations;
}

void b2ParticleSystem_SetStrictContactCheck( b2ParticleSystemId systemId, bool enabled )
{
	b2World* world = NULL;
	b2ParticleSystem* system = b2GetUnlockedParticleSystem( systemId, &world );
	if ( system == NULL )
	{
		return;
	}
	system->def.strictContactCheck = enabled;
}

bool b2ParticleSystem_GetStrictContactCheck( b2ParticleSystemId systemId )
{
	b2ParticleSystem* system = b2GetParticleSystemFromId( systemId );
	return system->def.strictContactCheck;
}

// As LiquidFun SetDestructionByAge
void b2ParticleSystem_SetDestructionByAge( b2ParticleSystemId systemId, bool enabled )
{
	b2World* world = NULL;
	b2ParticleSystem* system = b2GetUnlockedParticleSystem( systemId, &world );
	if ( system == NULL )
	{
		return;
	}

	// LiquidFun tracks the age of all particles while this is enabled. The age only matters when the
	// system is full, so the tracking starts when a maximum count is also set.
	if ( enabled && system->def.maxCount > 0 )
	{
		b2RequestParticleExpirationTimes( system );
	}

	system->def.destroyByAge = enabled;
}

bool b2ParticleSystem_GetDestructionByAge( b2ParticleSystemId systemId )
{
	b2ParticleSystem* system = b2GetParticleSystemFromId( systemId );
	return system->def.destroyByAge;
}

uint32_t b2ParticleSystem_GetAllParticleFlags( b2ParticleSystemId systemId )
{
	b2ParticleSystem* system = b2GetParticleSystemFromId( systemId );
	return system->allParticleFlags;
}

uint32_t b2ParticleSystem_GetAllGroupFlags( b2ParticleSystemId systemId )
{
	b2ParticleSystem* system = b2GetParticleSystemFromId( systemId );
	return system->allGroupFlags & ~(uint32_t)b2_particleGroupInternalMask;
}

b2Vec2 b2ParticleSystem_GetParticlePosition( b2ParticleSystemId systemId, int index )
{
	b2ParticleSystem* system = b2GetParticleSystemFromId( systemId );
	B2_CHECK_INPUT_RETURN( 0 <= index && index < system->count, b2Vec2_zero );
	return system->buffers.positions[index];
}

void b2ParticleSystem_SetParticlePosition( b2ParticleSystemId systemId, int index, b2Vec2 position )
{
	B2_CHECK_INPUT( b2IsValidVec2( position ) );
	b2World* world = NULL;
	b2ParticleSystem* system = b2GetUnlockedParticleSystem( systemId, &world );
	if ( system == NULL )
	{
		return;
	}
	B2_CHECK_INPUT( 0 <= index && index < system->count );
	system->buffers.positions[index] = position;
	system->stamp += 1;
}

b2Vec2 b2ParticleSystem_GetParticleVelocity( b2ParticleSystemId systemId, int index )
{
	b2ParticleSystem* system = b2GetParticleSystemFromId( systemId );
	B2_CHECK_INPUT_RETURN( 0 <= index && index < system->count, b2Vec2_zero );
	return system->buffers.velocities[index];
}

void b2ParticleSystem_SetParticleVelocity( b2ParticleSystemId systemId, int index, b2Vec2 velocity )
{
	B2_CHECK_INPUT( b2IsValidVec2( velocity ) );
	b2World* world = NULL;
	b2ParticleSystem* system = b2GetUnlockedParticleSystem( systemId, &world );
	if ( system == NULL )
	{
		return;
	}
	B2_CHECK_INPUT( 0 <= index && index < system->count );
	system->buffers.velocities[index] = velocity;
	system->stamp += 1;
}

// Lifetimes, as LiquidFun. timeElapsed is a 32.32 fixed point time in units of the lifetime granularity.

int b2GetQuantizedTimeElapsed( const b2ParticleSystem* system )
{
	return (int)( system->timeElapsed >> 32 );
}

static int64_t b2LifetimeToExpirationTime( const b2ParticleSystem* system, float lifetime )
{
	return system->timeElapsed + (int64_t)( ( lifetime / system->def.lifetimeGranularity ) * (float)( 1LL << 32 ) );
}

static float b2ParticleSystem_ExpirationTimeToLifetimeInternal( const b2ParticleSystem* system, int expirationTime )
{
	return (float)( expirationTime > 0 ? expirationTime - b2GetQuantizedTimeElapsed( system ) : expirationTime ) *
		   system->def.lifetimeGranularity;
}

// As LiquidFun SetParticleLifetime
void b2SetParticleLifetimeInternal( b2ParticleSystem* system, int index, float lifetime )
{
	b2RequestParticleExpirationTimes( system );

	int quantizedLifetime = (int)( lifetime / system->def.lifetimeGranularity );

	// Use a negative lifetime so that it's possible to track which of the infinite lifetime particles
	// are older.
	int newExpirationTime =
		quantizedLifetime > 0 ? b2GetQuantizedTimeElapsed( system ) + quantizedLifetime : quantizedLifetime;
	if ( newExpirationTime != system->buffers.expirationTimes[index] )
	{
		system->buffers.expirationTimes[index] = newExpirationTime;
		system->expirationTimesRequireSorting = true;
	}
}

typedef struct b2ExpirationSortItem
{
	int expirationTime;
	int index;
} b2ExpirationSortItem;

// As LiquidFun ExpirationTimeComparator: infinite lifetimes first, then by decreasing expiration time.
// Ties are broken by particle index so that the order is unique.
static int b2CompareExpirationItems( const void* a, const void* b )
{
	const b2ExpirationSortItem* itemA = a;
	const b2ExpirationSortItem* itemB = b;
	bool infiniteA = itemA->expirationTime <= 0;
	bool infiniteB = itemB->expirationTime <= 0;
	if ( infiniteA != infiniteB )
	{
		return infiniteA ? -1 : 1;
	}

	if ( itemA->expirationTime != itemB->expirationTime )
	{
		return itemA->expirationTime > itemB->expirationTime ? -1 : 1;
	}

	return itemA->index < itemB->index ? -1 : ( itemA->index > itemB->index ? 1 : 0 );
}

static void b2SortExpirationTimes( b2ParticleSystem* system )
{
	int count = system->count;
	if ( system->expirationTimesRequireSorting == false || count == 0 )
	{
		system->expirationTimesRequireSorting = false;
		return;
	}

	b2ExpirationSortItem* items = b2Alloc( count * (int)sizeof( b2ExpirationSortItem ) );
	const int* expirationTimes = system->buffers.expirationTimes;
	int* order = system->indexByExpirationTime;
	for ( int i = 0; i < count; ++i )
	{
		items[i].index = order[i];
		items[i].expirationTime = expirationTimes[order[i]];
	}

	qsort( items, count, sizeof( b2ExpirationSortItem ), b2CompareExpirationItems );

	for ( int i = 0; i < count; ++i )
	{
		order[i] = items[i].index;
	}

	b2Free( items, count * (int)sizeof( b2ExpirationSortItem ) );
	system->expirationTimesRequireSorting = false;
}

// As LiquidFun SolveLifetimes. Runs once per step.
void b2SolveParticleLifetimes( b2ParticleSystem* system, float timeStep )
{
	// Update the time elapsed.
	system->timeElapsed = b2LifetimeToExpirationTime( system, timeStep );

	if ( system->buffers.expirationTimes == NULL )
	{
		return;
	}

	// Get the floor (non-fractional component) of the elapsed time.
	int quantizedTimeElapsed = b2GetQuantizedTimeElapsed( system );

	b2SortExpirationTimes( system );

	const int* expirationTimes = system->buffers.expirationTimes;
	const int* order = system->indexByExpirationTime;

	// Destroy particles which have expired.
	for ( int i = system->count - 1; i >= 0; --i )
	{
		int particleIndex = order[i];
		int expirationTime = expirationTimes[particleIndex];

		// If no particles need to be destroyed, skip this.
		if ( quantizedTimeElapsed < expirationTime || expirationTime <= 0 )
		{
			break;
		}

		// Destroy this particle.
		b2SetParticleFlagsInternal( system, particleIndex, system->buffers.flags[particleIndex] | b2_zombieParticle );
	}
}

// As LiquidFun DestroyOldestParticle. Unlike LiquidFun the order is sorted first if particles were
// created or lifetimes changed since the last step, so the oldest particle is found even then.
void b2DestroyOldestParticleInternal( b2ParticleSystem* system, int index )
{
	int particleCount = system->count;
	B2_ASSERT( 0 <= index && index < particleCount );
	b2RequestParticleExpirationTimes( system );
	b2SortExpirationTimes( system );

	// Destroy the oldest particle (preferring to destroy finite lifetime particles first) to free a slot
	// in the buffer.
	const int* order = system->indexByExpirationTime;
	int oldestFiniteLifetimeParticle = order[particleCount - ( index + 1 )];
	int oldestInfiniteLifetimeParticle = order[index];
	int destroyIndex = system->buffers.expirationTimes[oldestFiniteLifetimeParticle] > 0
						   ? oldestFiniteLifetimeParticle
						   : oldestInfiniteLifetimeParticle;
	b2SetParticleFlagsInternal( system, destroyIndex, system->buffers.flags[destroyIndex] | b2_zombieParticle );
}

void b2ParticleSystem_DestroyOldestParticle( b2ParticleSystemId systemId, int index )
{
	b2World* world = NULL;
	b2ParticleSystem* system = b2GetUnlockedParticleSystem( systemId, &world );
	if ( system == NULL )
	{
		return;
	}

	B2_CHECK_INPUT( 0 <= index && index < system->count );
	b2DestroyOldestParticleInternal( system, index );
}

void b2ParticleSystem_SetParticleLifetime( b2ParticleSystemId systemId, int index, float lifetime )
{
	B2_CHECK_INPUT( b2IsValidFloat( lifetime ) );
	b2World* world = NULL;
	b2ParticleSystem* system = b2GetUnlockedParticleSystem( systemId, &world );
	if ( system == NULL )
	{
		return;
	}

	B2_CHECK_INPUT( 0 <= index && index < system->count );
	b2SetParticleLifetimeInternal( system, index, lifetime );
}

float b2ParticleSystem_GetParticleLifetime( b2ParticleSystemId systemId, int index )
{
	b2ParticleSystem* system = b2GetParticleSystemFromId( systemId );
	B2_CHECK_INPUT_RETURN( 0 <= index && index < system->count, 0.0f );
	if ( system->buffers.expirationTimes == NULL )
	{
		return 0.0f;
	}
	return b2ParticleSystem_ExpirationTimeToLifetimeInternal( system, system->buffers.expirationTimes[index] );
}

const int* b2ParticleSystem_GetExpirationTimes( b2ParticleSystemId systemId )
{
	b2ParticleSystem* system = b2GetParticleSystemFromId( systemId );
	b2RequestParticleExpirationTimes( system );
	return system->buffers.expirationTimes;
}

const int* b2ParticleSystem_GetIndicesByExpirationTime( b2ParticleSystemId systemId )
{
	b2World* world = NULL;
	b2ParticleSystem* system = b2GetUnlockedParticleSystem( systemId, &world );
	if ( system == NULL )
	{
		return NULL;
	}

	b2RequestParticleExpirationTimes( system );
	b2SortExpirationTimes( system );
	return system->indexByExpirationTime;
}

// As LiquidFun b2CalculateParticleIterations
int b2CalculateParticleIterations( float gravity, float radius, float timeStep )
{
	// In some situations you may want more particle iterations than this, but to avoid excessive cycle
	// cost, don't recommend more than this.
	const int maxRecommendedIterations = 8;
	const float radiusThreshold = 0.01f;
	int iterations = (int)ceilf( sqrtf( gravity / ( radiusThreshold * radius ) ) * timeStep );
	return b2ClampInt( iterations, 1, maxRecommendedIterations );
}

float b2ParticleSystem_ExpirationTimeToLifetime( b2ParticleSystemId systemId, int expirationTime )
{
	b2ParticleSystem* system = b2GetParticleSystemFromId( systemId );
	return b2ParticleSystem_ExpirationTimeToLifetimeInternal( system, expirationTime );
}

// Handles. handleIndices holds the particle index of each handle, B2_NULL_INDEX once the particle is
// destroyed and B2_PARTICLE_FREE_HANDLE for released handles.
#define B2_PARTICLE_FREE_HANDLE ( -2 )

int b2ParticleSystem_GetParticleHandle( b2ParticleSystemId systemId, int index )
{
	b2World* world = NULL;
	b2ParticleSystem* system = b2GetUnlockedParticleSystem( systemId, &world );
	if ( system == NULL )
	{
		return B2_NULL_INDEX;
	}

	B2_CHECK_INPUT_RETURN( 0 <= index && index < system->count, B2_NULL_INDEX );
	b2RequestParticleHandles( system );

	int handle = system->buffers.handles[index];
	if ( handle != B2_NULL_INDEX )
	{
		return handle;
	}

	handle = b2AllocId( &system->handlePool );
	if ( handle == system->handleIndices.count )
	{
		b2Array_Push( system->handleIndices, index );
	}
	else
	{
		B2_ASSERT( system->handleIndices.data[handle] == B2_PARTICLE_FREE_HANDLE );
		system->handleIndices.data[handle] = index;
	}

	system->buffers.handles[index] = handle;
	return handle;
}

int b2ParticleSystem_GetParticleIndex( b2ParticleSystemId systemId, int handle )
{
	b2ParticleSystem* system = b2GetParticleSystemFromId( systemId );
	if ( handle < 0 || system->handleIndices.count <= handle )
	{
		return B2_NULL_INDEX;
	}

	int index = system->handleIndices.data[handle];
	return index >= 0 ? index : B2_NULL_INDEX;
}

void b2ParticleSystem_ReleaseParticleHandle( b2ParticleSystemId systemId, int handle )
{
	b2World* world = NULL;
	b2ParticleSystem* system = b2GetUnlockedParticleSystem( systemId, &world );
	if ( system == NULL )
	{
		return;
	}

	B2_CHECK_INPUT( 0 <= handle && handle < system->handleIndices.count );
	int index = system->handleIndices.data[handle];
	B2_CHECK_INPUT( index != B2_PARTICLE_FREE_HANDLE );
	if ( index >= 0 )
	{
		B2_ASSERT( system->buffers.handles[index] == handle );
		system->buffers.handles[index] = B2_NULL_INDEX;
	}

	system->handleIndices.data[handle] = B2_PARTICLE_FREE_HANDLE;
	b2FreeId( &system->handlePool, handle );
}

const b2ParticlePair* b2ParticleSystem_GetPairs( b2ParticleSystemId systemId )
{
	b2ParticleSystem* system = b2GetParticleSystemFromId( systemId );
	return system->pairs.data;
}

int b2ParticleSystem_GetPairCount( b2ParticleSystemId systemId )
{
	b2ParticleSystem* system = b2GetParticleSystemFromId( systemId );
	return system->pairs.count;
}

const b2ParticleTriad* b2ParticleSystem_GetTriads( b2ParticleSystemId systemId )
{
	b2ParticleSystem* system = b2GetParticleSystemFromId( systemId );
	return system->triads.data;
}

int b2ParticleSystem_GetTriadCount( b2ParticleSystemId systemId )
{
	b2ParticleSystem* system = b2GetParticleSystemFromId( systemId );
	return system->triads.count;
}

const b2ParticlePair* b2ParticleSystem_GetGumBonds( b2ParticleSystemId systemId )
{
	b2ParticleSystem* system = b2GetParticleSystemFromId( systemId );
	return system->gumBonds.data;
}

int b2ParticleSystem_GetGumBondCount( b2ParticleSystemId systemId )
{
	b2ParticleSystem* system = b2GetParticleSystemFromId( systemId );
	return system->gumBonds.count;
}

int b2ParticleSystem_GetParticleGroupCount( b2ParticleSystemId systemId )
{
	b2ParticleSystem* system = b2GetParticleSystemFromId( systemId );
	return system->groupIds.count;
}

int b2ParticleSystem_GetParticleGroups( b2ParticleSystemId systemId, b2ParticleGroupId* groupIds, int capacity )
{
	b2ParticleSystem* system = b2GetParticleSystemFromId( systemId );
	b2World* world = b2GetWorld( systemId.world0 );
	int count = b2MinInt( capacity, system->groupIds.count );
	for ( int i = 0; i < count; ++i )
	{
		int groupIndex = system->groupIds.data[i];
		b2ParticleGroup* group = b2Array_Get( world->particleGroups, groupIndex );
		groupIds[i] = (b2ParticleGroupId){ groupIndex + 1, systemId.world0, group->generation };
	}
	return count;
}
