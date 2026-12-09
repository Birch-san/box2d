// SPDX-FileCopyrightText: 2026 Erin Catto
// SPDX-License-Identifier: MIT

#include "particle_scenes.h"
#include "particle_system.h"
#include "physics_world.h"
#include "test_macros.h"

#include "box2d/box2d.h"
#include "box2d/particle.h"

#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

// Particle system tests. Some tests use internal functions to check layout invariants.

typedef struct TestRandom
{
	uint32_t state;
} TestRandom;

static float RandomFloat( TestRandom* random, float lower, float upper )
{
	random->state = 1664525u * random->state + 1013904223u;
	float unit = (float)( random->state >> 8 ) * ( 1.0f / 16777216.0f );
	return lower + ( upper - lower ) * unit;
}

// A closed static box with interior [-halfWidth, halfWidth] x [0, height]
static b2BodyId CreateContainer( b2WorldId worldId, float halfWidth, float height )
{
	b2BodyDef bodyDef = b2DefaultBodyDef();
	b2BodyId bodyId = b2CreateBody( worldId, &bodyDef );
	b2ShapeDef shapeDef = b2DefaultShapeDef();

	float t = 0.5f;
	b2Polygon floor = b2MakeOffsetBox( halfWidth + t, 0.5f * t, (b2Vec2){ 0.0f, -0.5f * t }, b2Rot_identity );
	b2Polygon ceiling = b2MakeOffsetBox( halfWidth + t, 0.5f * t, (b2Vec2){ 0.0f, height + 0.5f * t }, b2Rot_identity );
	b2Polygon left = b2MakeOffsetBox( 0.5f * t, 0.5f * height + t, (b2Vec2){ -halfWidth - 0.5f * t, 0.5f * height },
									  b2Rot_identity );
	b2Polygon right =
		b2MakeOffsetBox( 0.5f * t, 0.5f * height + t, (b2Vec2){ halfWidth + 0.5f * t, 0.5f * height }, b2Rot_identity );
	b2CreatePolygonShape( bodyId, &shapeDef, &floor );
	b2CreatePolygonShape( bodyId, &shapeDef, &ceiling );
	b2CreatePolygonShape( bodyId, &shapeDef, &left );
	b2CreatePolygonShape( bodyId, &shapeDef, &right );
	return bodyId;
}

static b2ParticleSystemId CreateSystem( b2WorldId worldId, float radius )
{
	b2ParticleSystemDef systemDef = b2DefaultParticleSystemDef();
	systemDef.radius = radius;
	return b2CreateParticleSystem( worldId, &systemDef );
}

// Fill a box region with a particle group
static b2ParticleGroupId CreateBlock( b2ParticleSystemId systemId, b2Vec2 center, float halfWidth, float halfHeight )
{
	b2Polygon box = b2MakeBox( halfWidth, halfHeight );
	b2ParticleGroupDef groupDef = b2DefaultParticleGroupDef();
	groupDef.shape = b2MakeProxy( box.vertices, box.count, 0.0f );
	groupDef.position = center;
	return b2CreateParticleGroup( systemId, &groupDef );
}

static int ParticleLifecycleTest( void )
{
	size_t byteCount = b2GetByteCount();

	b2WorldDef worldDef = b2DefaultWorldDef();
	b2WorldId worldId = b2CreateWorld( &worldDef );
	CreateContainer( worldId, 2.0f, 4.0f );

	b2ParticleSystemId systemId = CreateSystem( worldId, 0.1f );
	ENSURE( b2ParticleSystem_IsValid( systemId ) );
	ENSURE( b2ParticleSystem_GetParticleCount( systemId ) == 0 );

	// Single particles
	b2ParticleDef particleDef = b2DefaultParticleDef();
	particleDef.position = (b2Vec2){ 0.0f, 1.0f };
	int index0 = b2ParticleSystem_CreateParticle( systemId, &particleDef );
	particleDef.position = (b2Vec2){ 0.5f, 1.0f };
	particleDef.color = (b2ParticleColor){ 255, 0, 0, 255 };
	int index1 = b2ParticleSystem_CreateParticle( systemId, &particleDef );
	ENSURE( index0 == 0 && index1 == 1 );
	ENSURE( b2ParticleSystem_GetParticleCount( systemId ) == 2 );
	ENSURE( b2ParticleSystem_GetColors( systemId )[1].r == 255 );
	ENSURE( b2ParticleSystem_GetColors( systemId )[0].r == 0 );

	// A group from a polygon
	b2ParticleGroupId groupId = CreateBlock( systemId, (b2Vec2){ 0.0f, 2.0f }, 0.5f, 0.5f );
	ENSURE( b2ParticleGroup_IsValid( groupId ) );
	int groupCount = b2ParticleGroup_GetParticleCount( groupId );
	ENSURE( groupCount > 0 );
	ENSURE( b2ParticleSystem_GetParticleCount( systemId ) == 2 + groupCount );
	ENSURE( B2_ID_EQUALS( b2ParticleSystem_GetParticleGroup( systemId, 2 ), groupId ) );
	ENSURE( B2_IS_NULL( b2ParticleSystem_GetParticleGroup( systemId, 0 ) ) );

	// Aggregates of a symmetric block at rest
	float stride = 0.75f * 0.2f;
	float particleMass = stride * stride;
	ENSURE_SMALL( b2ParticleGroup_GetMass( groupId ) - groupCount * particleMass, 1e-4f );
	b2Vec2 center = b2ParticleGroup_GetCenter( groupId );
	ENSURE_SMALL( center.y - 2.0f, 0.1f );
	ENSURE( b2ParticleGroup_GetInertia( groupId ) > 0.0f );
	ENSURE_SMALL( b2ParticleGroup_GetAngularVelocity( groupId ), 1e-6f );

	b2ParticleGroup_ApplyLinearImpulse( groupId, (b2Vec2){ b2ParticleGroup_GetMass( groupId ), 0.0f } );
	ENSURE_SMALL( b2ParticleGroup_GetLinearVelocity( groupId ).x - 1.0f, 1e-4f );

	// A circle group joined into the same group
	b2ParticleGroupDef circleDef = b2DefaultParticleGroupDef();
	b2Vec2 origin = b2Vec2_zero;
	circleDef.shape = b2MakeProxy( &origin, 1, 0.3f );
	circleDef.position = (b2Vec2){ -1.0f, 2.0f };
	circleDef.groupId = groupId;
	b2ParticleGroupId joinedId = b2CreateParticleGroup( systemId, &circleDef );
	ENSURE( B2_ID_EQUALS( joinedId, groupId ) );
	ENSURE( b2ParticleGroup_GetParticleCount( groupId ) > groupCount );

	// Explicit positions in a group that can be empty
	b2Vec2 points[3] = { { 1.0f, 3.0f }, { 1.2f, 3.0f }, { 1.4f, 3.0f } };
	b2ParticleGroupDef pointsDef = b2DefaultParticleGroupDef();
	pointsDef.positions = points;
	pointsDef.positionCount = 3;
	pointsDef.groupFlags = b2_particleGroupCanBeEmpty;
	b2ParticleGroupId pointsGroupId = b2CreateParticleGroup( systemId, &pointsDef );
	ENSURE( b2ParticleGroup_GetParticleCount( pointsGroupId ) == 3 );

	int totalCount = b2ParticleSystem_GetParticleCount( systemId );

	// Destroying a particle flags it, it is removed by the step
	b2ParticleSystem_DestroyParticle( systemId, index0 );
	ENSURE( b2ParticleSystem_GetParticleCount( systemId ) == totalCount );
	ENSURE( b2ParticleSystem_GetParticleFlags( systemId, index0 ) & b2_zombieParticle );

	b2World_Step( worldId, 1.0f / 60.0f, 4 );
	ENSURE( b2ParticleSystem_GetParticleCount( systemId ) == totalCount - 1 );
	ENSURE( b2World_GetCounters( worldId ).particleCount == totalCount - 1 );

	// Destroying a group destroys its particles
	int joinedCount = b2ParticleGroup_GetParticleCount( groupId );
	b2DestroyParticleGroup( groupId );
	ENSURE( b2ParticleGroup_IsValid( groupId ) == false );
	b2World_Step( worldId, 1.0f / 60.0f, 4 );
	ENSURE( b2ParticleSystem_GetParticleCount( systemId ) == totalCount - 1 - joinedCount );

	// Destroying all particles of a group that can be empty keeps the group
	const int* groupIndices = b2ParticleSystem_GetGroupIndices( systemId );
	int count = b2ParticleSystem_GetParticleCount( systemId );
	for ( int i = 0; i < count; ++i )
	{
		if ( groupIndices[i] == pointsGroupId.index1 - 1 )
		{
			b2ParticleSystem_DestroyParticle( systemId, i );
		}
	}
	b2World_Step( worldId, 1.0f / 60.0f, 4 );
	ENSURE( b2ParticleGroup_IsValid( pointsGroupId ) );
	ENSURE( b2ParticleGroup_GetParticleCount( pointsGroupId ) == 0 );
	ENSURE( b2ParticleSystem_GetParticleCount( systemId ) == 1 );

	// A group that cannot be empty is destroyed when its last particle is
	b2ParticleGroupId smallId = CreateBlock( systemId, (b2Vec2){ 0.0f, 1.0f }, 0.1f, 0.1f );
	ENSURE( b2ParticleGroup_GetParticleCount( smallId ) > 0 );
	groupIndices = b2ParticleSystem_GetGroupIndices( systemId );
	count = b2ParticleSystem_GetParticleCount( systemId );
	for ( int i = 0; i < count; ++i )
	{
		if ( groupIndices[i] == smallId.index1 - 1 )
		{
			b2ParticleSystem_DestroyParticle( systemId, i );
		}
	}
	b2World_Step( worldId, 1.0f / 60.0f, 4 );
	ENSURE( b2ParticleGroup_IsValid( smallId ) == false );

	// System destruction
	b2ParticleSystemId otherId = CreateSystem( worldId, 0.05f );
	CreateBlock( otherId, (b2Vec2){ 0.0f, 1.0f }, 0.3f, 0.3f );
	b2DestroyParticleSystem( systemId );
	ENSURE( b2ParticleSystem_IsValid( systemId ) == false );
	ENSURE( b2ParticleGroup_IsValid( pointsGroupId ) == false );
	ENSURE( b2ParticleSystem_IsValid( otherId ) );
	b2World_Step( worldId, 1.0f / 60.0f, 4 );

	// The slot is reused with a new generation
	b2ParticleSystemId thirdId = CreateSystem( worldId, 0.1f );
	ENSURE( thirdId.index1 == systemId.index1 && thirdId.generation != systemId.generation );
	CreateBlock( thirdId, (b2Vec2){ 1.0f, 1.0f }, 0.3f, 0.3f );
	b2World_Step( worldId, 1.0f / 60.0f, 4 );

	// World teardown with live systems and groups
	b2DestroyWorld( worldId );
	ENSURE( b2ParticleSystem_IsValid( otherId ) == false );
	ENSURE( b2GetByteCount() == byteCount );

	return 0;
}

// The sort permutes every per particle buffer consistently: user data, colors, flags and groups stay
// attached to their particle.
static int ParticlePermutationTest( void )
{
	b2WorldDef worldDef = b2DefaultWorldDef();
	b2WorldId worldId = b2CreateWorld( &worldDef );
	CreateContainer( worldId, 2.0f, 4.0f );
	b2ParticleSystemId systemId = CreateSystem( worldId, 0.05f );

	b2ParticleGroupId groupId = CreateBlock( systemId, (b2Vec2){ 1.0f, 1.0f }, 0.5f, 0.5f );

	TestRandom random = { 99 };
	int singleCount = 1000;
	for ( int i = 0; i < singleCount; ++i )
	{
		b2ParticleDef particleDef = b2DefaultParticleDef();
		particleDef.position = (b2Vec2){ RandomFloat( &random, -1.9f, 0.0f ), RandomFloat( &random, 0.1f, 3.0f ) };
		particleDef.velocity = (b2Vec2){ RandomFloat( &random, -1.0f, 1.0f ), RandomFloat( &random, -1.0f, 1.0f ) };
		particleDef.color = (b2ParticleColor){ (uint8_t)( i & 0xFF ), (uint8_t)( i >> 8 ), 7, 255 };
		particleDef.userData = (void*)(intptr_t)( i + 1 );
		particleDef.flags = ( i % 3 == 0 ) ? b2_viscousParticle : b2_waterParticle;
		b2ParticleSystem_CreateParticle( systemId, &particleDef );
	}

	int groupCount = b2ParticleGroup_GetParticleCount( groupId );
	int count = b2ParticleSystem_GetParticleCount( systemId );
	ENSURE( count == singleCount + groupCount );

	// Destroy a few to exercise compaction
	for ( int i = 0; i < count; i += 17 )
	{
		void* userData = b2ParticleSystem_GetParticleUserData( systemId )[i];
		if ( userData != NULL )
		{
			b2ParticleSystem_DestroyParticle( systemId, i );
		}
	}

	for ( int step = 0; step < 60; ++step )
	{
		b2World_Step( worldId, 1.0f / 60.0f, 4 );
	}

	count = b2ParticleSystem_GetParticleCount( systemId );
	void** userData = b2ParticleSystem_GetParticleUserData( systemId );
	const b2ParticleColor* colors = b2ParticleSystem_GetColors( systemId );
	const uint32_t* flags = b2ParticleSystem_GetFlags( systemId );
	const int* groupIndices = b2ParticleSystem_GetGroupIndices( systemId );

	char* seen = calloc( singleCount + 1, 1 );
	int groupSeen = 0;
	for ( int i = 0; i < count; ++i )
	{
		int id = (int)(intptr_t)userData[i];
		if ( id == 0 )
		{
			ENSURE( groupIndices[i] == groupId.index1 - 1 );
			ENSURE( colors[i].a == 0 );
			groupSeen += 1;
			continue;
		}

		int k = id - 1;
		ENSURE( 0 <= k && k < singleCount );
		ENSURE( seen[id] == 0 );
		seen[id] = 1;
		ENSURE( colors[i].r == ( k & 0xFF ) && colors[i].g == ( k >> 8 ) && colors[i].b == 7 );
		uint32_t expectedFlags = ( k % 3 == 0 ) ? (uint32_t)b2_viscousParticle : 0u;
		ENSURE( flags[i] == expectedFlags );
		ENSURE( groupIndices[i] == B2_NULL_INDEX );
	}

	free( seen );
	ENSURE( groupSeen == b2ParticleGroup_GetParticleCount( groupId ) );

	b2DestroyWorld( worldId );
	return 0;
}

typedef struct PoolStats
{
	bool finite;
	bool inside;
	float meanSpeed;
	float maxSpeed;
	float meanHeight;
} PoolStats;

static PoolStats ComputePoolStats( b2ParticleSystemId systemId, float halfWidth, float height, float tolerance )
{
	PoolStats stats = { true, true, 0.0f, 0.0f, 0.0f };
	int count = b2ParticleSystem_GetParticleCount( systemId );
	const b2Vec2* positions = b2ParticleSystem_GetPositions( systemId );
	const b2Vec2* velocities = b2ParticleSystem_GetVelocities( systemId );
	for ( int i = 0; i < count; ++i )
	{
		b2Vec2 p = positions[i];
		b2Vec2 v = velocities[i];
		if ( b2IsValidVec2( p ) == false || b2IsValidVec2( v ) == false )
		{
			stats.finite = false;
			continue;
		}

		if ( p.x < -halfWidth - tolerance || halfWidth + tolerance < p.x || p.y < -tolerance ||
			 height + tolerance < p.y )
		{
			stats.inside = false;
		}

		float speed = b2Length( v );
		stats.meanSpeed += speed;
		stats.maxSpeed = b2MaxFloat( stats.maxSpeed, speed );
		stats.meanHeight += p.y;
	}

	if ( count > 0 )
	{
		stats.meanSpeed /= count;
		stats.meanHeight /= count;
	}

	return stats;
}

// Particles in a closed static box stay inside, stay finite and settle.
static int ParticlePoolTest( void )
{
	b2WorldDef worldDef = b2DefaultWorldDef();
	b2WorldId worldId = b2CreateWorld( &worldDef );

	float halfWidth = 2.0f;
	float height = 4.0f;
	float radius = 0.05f;
	CreateContainer( worldId, halfWidth, height );

	b2ParticleSystemId systemId = CreateSystem( worldId, radius );

	// A dam break against the left wall
	CreateBlock( systemId, (b2Vec2){ -1.2f, 1.3f }, 0.75f, 1.25f );
	int count = b2ParticleSystem_GetParticleCount( systemId );
	ENSURE( count > 500 );

	// 900 steps: the slosh of the dam break decays slowly. Mean speeds 0.30, 0.060, 0.042, 0.032 after
	// 300, 600, 900, 1200 steps, 0.005 after 2400.
	for ( int i = 0; i < 900; ++i )
	{
		b2World_Step( worldId, 1.0f / 60.0f, 4 );

		if ( i % 100 == 0 )
		{
			PoolStats stats = ComputePoolStats( systemId, halfWidth, height, 2.0f * radius );
			ENSURE( stats.finite );
			ENSURE( stats.inside );
		}
	}

	PoolStats stats = ComputePoolStats( systemId, halfWidth, height, 2.0f * radius );
	ENSURE( stats.finite );
	ENSURE( stats.inside );
	ENSURE( b2ParticleSystem_GetParticleCount( systemId ) == count );

	// Settled: small kinetic energy
	ENSURE( stats.meanSpeed < 0.05f );
	ENSURE( stats.maxSpeed < 0.5f );

	// The column spread over the floor
	ENSURE( stats.meanHeight < 0.6f );

	ENSURE( b2ParticleSystem_GetContactCount( systemId ) > count );
	ENSURE( b2ParticleSystem_GetBodyContactCount( systemId ) > 0 );

	b2DestroyWorld( worldId );
	return 0;
}

typedef struct CouplingResult
{
	float boxHeight;
	float meanParticleHeight;
	float centerHeight;
	float sideHeight;
	int boxContactCount;
} CouplingResult;

static CouplingResult RunCoupling( bool withParticles, bool withBox )
{
	CouplingResult result = { 0 };

	b2WorldDef worldDef = b2DefaultWorldDef();
	b2WorldId worldId = b2CreateWorld( &worldDef );

	float halfWidth = 1.5f;
	CreateContainer( worldId, halfWidth, 4.0f );

	b2ParticleSystemId systemId = b2_nullParticleSystemId;
	if ( withParticles )
	{
		systemId = CreateSystem( worldId, 0.05f );
		CreateBlock( systemId, (b2Vec2){ 0.0f, 0.6f }, halfWidth - 0.05f, 0.55f );
	}

	b2BodyId bodyId = b2_nullBodyId;
	b2ShapeId shapeId = b2_nullShapeId;
	if ( withBox )
	{
		b2BodyDef bodyDef = b2DefaultBodyDef();
		bodyDef.type = b2_dynamicBody;
		bodyDef.position = (b2Pos){ 0.0f, 2.0f };
		bodyId = b2CreateBody( worldId, &bodyDef );
		b2ShapeDef shapeDef = b2DefaultShapeDef();
		shapeDef.density = 0.4f;
		b2Polygon box = b2MakeBox( 0.4f, 0.15f );
		shapeId = b2CreatePolygonShape( bodyId, &shapeDef, &box );
	}

	for ( int i = 0; i < 360; ++i )
	{
		b2World_Step( worldId, 1.0f / 60.0f, 4 );
	}

	if ( withBox )
	{
		result.boxHeight = (float)b2Body_GetPosition( bodyId ).y;
	}

	if ( withParticles )
	{
		PoolStats stats = ComputePoolStats( systemId, halfWidth, 4.0f, 0.1f );
		result.meanParticleHeight = stats.meanHeight;

		// Mean height of the particles under the box footprint and beside it
		int count = b2ParticleSystem_GetParticleCount( systemId );
		const b2Vec2* positions = b2ParticleSystem_GetPositions( systemId );
		int centerCount = 0, sideCount = 0;
		for ( int i = 0; i < count; ++i )
		{
			if ( fabsf( positions[i].x ) < 0.3f )
			{
				result.centerHeight += positions[i].y;
				centerCount += 1;
			}
			else if ( fabsf( positions[i].x ) > 0.6f )
			{
				result.sideHeight += positions[i].y;
				sideCount += 1;
			}
		}
		result.centerHeight /= b2MaxFloat( 1.0f, (float)centerCount );
		result.sideHeight /= b2MaxFloat( 1.0f, (float)sideCount );

		const b2ParticleBodyContact* contacts = b2ParticleSystem_GetBodyContacts( systemId );
		int contactCount = b2ParticleSystem_GetBodyContactCount( systemId );
		for ( int i = 0; i < contactCount; ++i )
		{
			if ( withBox && B2_ID_EQUALS( contacts[i].shapeId, shapeId ) )
			{
				result.boxContactCount += 1;
			}
		}
	}

	b2DestroyWorld( worldId );
	return result;
}

// A light dynamic box is supported by a pool, and displaces the particles.
static int ParticleBodyCouplingTest( void )
{
	CouplingResult dry = RunCoupling( false, true );
	CouplingResult pool = RunCoupling( true, false );
	CouplingResult wet = RunCoupling( true, true );

	printf( "  box height: dry %g wet %g, mean particle height: pool %g wet %g, center %g %g, side %g %g, box contacts "
			"%d\n",
			dry.boxHeight, wet.boxHeight, pool.meanParticleHeight, wet.meanParticleHeight, pool.centerHeight,
			wet.centerHeight, pool.sideHeight, wet.sideHeight, wet.boxContactCount );

	// Without particles the box rests on the floor
	ENSURE_SMALL( dry.boxHeight - 0.15f, 0.05f );

	// With particles the box floats on the pool
	ENSURE( wet.boxHeight > dry.boxHeight + 0.3f );
	ENSURE( wet.boxContactCount > 0 );

	// Reaction: the box pushes the particles under it down and the particles beside it up
	ENSURE( wet.centerHeight < pool.centerHeight - 0.01f );
	ENSURE( wet.sideHeight > pool.sideHeight + 0.003f );

	return 0;
}

// Fast particles do not tunnel through thin static walls.
static int RunTunnel( float radius, bool segment )
{
	b2WorldDef worldDef = b2DefaultWorldDef();
	worldDef.gravity = b2Vec2_zero;
	b2WorldId worldId = b2CreateWorld( &worldDef );

	b2BodyDef bodyDef = b2DefaultBodyDef();
	b2BodyId groundId = b2CreateBody( worldId, &bodyDef );
	b2ShapeDef shapeDef = b2DefaultShapeDef();
	if ( segment )
	{
		b2Segment wall = { { 0.0f, -5.0f }, { 0.0f, 5.0f } };
		b2CreateSegmentShape( groundId, &shapeDef, &wall );
	}
	else
	{
		b2Polygon wall = b2MakeBox( 0.005f, 5.0f );
		b2CreatePolygonShape( groundId, &shapeDef, &wall );
	}

	b2ParticleSystemId systemId = CreateSystem( worldId, radius );

	// Particles approach at many offsets so they reach the wall at every phase of a step
	TestRandom random = { 7 };
	int count = 400;
	for ( int i = 0; i < count; ++i )
	{
		b2ParticleDef particleDef = b2DefaultParticleDef();
		particleDef.position = (b2Vec2){ RandomFloat( &random, -3.0f, -0.5f ), RandomFloat( &random, -4.0f, 4.0f ) };
		particleDef.velocity = (b2Vec2){ RandomFloat( &random, 50.0f, 200.0f ), RandomFloat( &random, -5.0f, 5.0f ) };
		b2ParticleSystem_CreateParticle( systemId, &particleDef );
	}

	int crossed = 0;
	for ( int step = 0; step < 120; ++step )
	{
		// Keep pushing the particles into the wall
		int n = b2ParticleSystem_GetParticleCount( systemId );
		b2ParticleSystem_ApplyForceRange( systemId, 0, n, (b2Vec2){ 100.0f * n, 0.0f } );
		b2World_Step( worldId, 1.0f / 60.0f, 4 );

		const b2Vec2* positions = b2ParticleSystem_GetPositions( systemId );
		for ( int i = 0; i < n; ++i )
		{
			if ( positions[i].x > 0.0f && fabsf( positions[i].y ) < 5.0f )
			{
				crossed += 1;
			}
		}
	}

	b2DestroyWorld( worldId );

	if ( crossed > 0 )
	{
		printf( "  radius=%g segment=%d crossed=%d\n", radius, segment, crossed );
	}

	return crossed;
}

static int ParticleTunnelTest( void )
{
	ENSURE( RunTunnel( 0.05f, true ) == 0 );
	ENSURE( RunTunnel( 0.05f, false ) == 0 );
	ENSURE( RunTunnel( 0.25f, true ) == 0 );
	ENSURE( RunTunnel( 0.25f, false ) == 0 );
	return 0;
}

// Particles in the box of the LiquidFun wave machine (a jointed dynamic box, 0.1 thick walls) must
// stay inside, with the motor turning the box and held still, with 1 and 3 iterations. Before the
// collision stage predicted body motion from the velocity before the particle phase, particles fell
// through the floor (the fluid's weight pushed the light box down in the particle stages).
static int RunWaveMachine( bool motor, int iterationCount, int stepCount )
{
	b2WorldDef worldDef = b2DefaultWorldDef();
	b2WorldId worldId = b2CreateWorld( &worldDef );
	ParticleScene scene;
	CreateParticleScene( &scene, worldId, e_particleWaveMachine );
	b2ParticleSystem_SetIterationCount( scene.systemId, iterationCount );

	int maxOutside = 0;
	for ( int step = 0; step < stepCount; ++step )
	{
		UpdateParticleScene( &scene, 1.0f / 60.0f );
		if ( motor == false )
		{
			b2RevoluteJoint_SetTargetMotorSpeed( scene.jointId, 0.0f );
		}

		b2World_Step( worldId, 1.0f / 60.0f, 4 );

		// Count particles beyond the middle of a wall
		b2WorldTransform xf = b2Body_GetTransform( scene.bodyId );
		b2Transform transform = { { (float)xf.p.x, (float)xf.p.y }, xf.q };
		int count = b2ParticleSystem_GetParticleCount( scene.systemId );
		const b2Vec2* positions = b2ParticleSystem_GetPositions( scene.systemId );
		int outside = 0;
		for ( int i = 0; i < count; ++i )
		{
			b2Vec2 local = b2InvTransformPoint( transform, positions[i] );
			if ( fabsf( local.x ) > 2.0f || fabsf( local.y ) > 1.0f )
			{
				outside += 1;
			}
		}

		maxOutside = b2MaxInt( maxOutside, outside );
	}

	b2DestroyWorld( worldId );
	return maxOutside;
}

static int ParticleWaveMachineTest( void )
{
	for ( int iterationCount = 1; iterationCount <= 3; iterationCount += 2 )
	{
		int moving = RunWaveMachine( true, iterationCount, 300 );
		int still = RunWaveMachine( false, iterationCount, 300 );
		printf( "  iterations=%d outside: motor %d still %d\n", iterationCount, moving, still );
		ENSURE( moving == 0 );
		ENSURE( still == 0 );
	}

	return 0;
}

// A cup open at the top: a floor and two walls of thickness 2 * t around [-halfWidth, halfWidth] x
// [-halfHeight, halfHeight]
static b2BodyId CreateCup( b2WorldId worldId, b2BodyType type, b2Vec2 position, float density, float halfWidth,
						   float halfHeight, float t )
{
	b2BodyDef bodyDef = b2DefaultBodyDef();
	bodyDef.type = type;
	bodyDef.position = (b2Pos){ position.x, position.y };
	b2BodyId bodyId = b2CreateBody( worldId, &bodyDef );
	b2ShapeDef shapeDef = b2DefaultShapeDef();
	shapeDef.density = density;
	b2Polygon floor = b2MakeOffsetBox( halfWidth + 2.0f * t, t, (b2Vec2){ 0.0f, -halfHeight - t }, b2Rot_identity );
	b2Polygon left = b2MakeOffsetBox( t, halfHeight, (b2Vec2){ -halfWidth - t, 0.0f }, b2Rot_identity );
	b2Polygon right = b2MakeOffsetBox( t, halfHeight, (b2Vec2){ halfWidth + t, 0.0f }, b2Rot_identity );
	b2CreatePolygonShape( bodyId, &shapeDef, &floor );
	b2CreatePolygonShape( bodyId, &shapeDef, &left );
	b2CreatePolygonShape( bodyId, &shapeDef, &right );
	return bodyId;
}

// A light dynamic cup full of water rests on the ground. No particle passes through its thin walls.
static int ParticleDynamicCupTest( void )
{
	for ( int iterationCount = 1; iterationCount <= 3; iterationCount += 2 )
	{
		b2WorldDef worldDef = b2DefaultWorldDef();
		b2WorldId worldId = b2CreateWorld( &worldDef );
		b2BodyDef bodyDef = b2DefaultBodyDef();
		b2BodyId groundId = b2CreateBody( worldId, &bodyDef );
		b2ShapeDef shapeDef = b2DefaultShapeDef();
		b2Polygon ground = b2MakeOffsetBox( 20.0f, 0.5f, (b2Vec2){ 0.0f, -0.5f }, b2Rot_identity );
		b2CreatePolygonShape( groundId, &shapeDef, &ground );

		float t = 0.04f;
		b2BodyId cupId = CreateCup( worldId, b2_dynamicBody, (b2Vec2){ 0.0f, 0.5f + 2.0f * t }, 0.2f, 1.0f, 0.5f, t );

		b2ParticleSystemDef systemDef = b2DefaultParticleSystemDef();
		systemDef.radius = 0.04f;
		systemDef.iterationCount = iterationCount;
		b2ParticleSystemId systemId = b2CreateParticleSystem( worldId, &systemDef );
		CreateBlock( systemId, (b2Vec2){ 0.0f, 0.45f }, 0.9f, 0.35f );

		int maxOutside = 0;
		for ( int step = 0; step < 300; ++step )
		{
			b2World_Step( worldId, 1.0f / 60.0f, 4 );

			b2WorldTransform xf = b2Body_GetTransform( cupId );
			b2Transform transform = { { (float)xf.p.x, (float)xf.p.y }, xf.q };
			int count = b2ParticleSystem_GetParticleCount( systemId );
			const b2Vec2* positions = b2ParticleSystem_GetPositions( systemId );
			int outside = 0;
			for ( int i = 0; i < count; ++i )
			{
				b2Vec2 local = b2InvTransformPoint( transform, positions[i] );
				if ( fabsf( local.x ) > 1.0f + t || local.y < -0.5f - t )
				{
					outside += 1;
				}
			}

			maxOutside = b2MaxInt( maxOutside, outside );
		}

		b2Vec2 cupPosition = { (float)b2Body_GetPosition( cupId ).x, (float)b2Body_GetPosition( cupId ).y };
		printf( "  iterations=%d outside %d, cup (%g, %g)\n", iterationCount, maxOutside, cupPosition.x, cupPosition.y );
		ENSURE( maxOutside == 0 );
		ENSURE( fabsf( cupPosition.y - ( 0.5f + 2.0f * t ) ) < 0.05f );
		b2DestroyWorld( worldId );
	}

	return 0;
}

// A fast kinematic paddle sweeps back and forth through still water. No particle ends up inside the
// paddle or passes through it.
static int RunPaddle( int iterationCount, float speed, int* insideCount )
{
	b2WorldDef worldDef = b2DefaultWorldDef();
	b2WorldId worldId = b2CreateWorld( &worldDef );
	CreateContainer( worldId, 3.0f, 2.0f );

	b2ParticleSystemDef systemDef = b2DefaultParticleSystemDef();
	systemDef.radius = 0.04f;
	systemDef.iterationCount = iterationCount;
	b2ParticleSystemId systemId = b2CreateParticleSystem( worldId, &systemDef );
	CreateBlock( systemId, (b2Vec2){ 0.2f, 0.4f }, 2.75f, 0.38f );

	float halfThickness = 0.04f;
	b2BodyDef bodyDef = b2DefaultBodyDef();
	bodyDef.type = b2_kinematicBody;
	bodyDef.position = (b2Pos){ -2.8f, 0.6f };
	b2BodyId paddleId = b2CreateBody( worldId, &bodyDef );
	b2ShapeDef shapeDef = b2DefaultShapeDef();
	b2Polygon box = b2MakeBox( halfThickness, 0.6f );
	b2CreatePolygonShape( paddleId, &shapeDef, &box );

	for ( int step = 0; step < 60; ++step )
	{
		b2World_Step( worldId, 1.0f / 60.0f, 4 );
	}

	b2Body_SetLinearVelocity( paddleId, (b2Vec2){ speed, 0.0f } );

	int crossed = 0;
	*insideCount = 0;
	int count = b2ParticleSystem_GetParticleCount( systemId );
	int* handles = malloc( count * sizeof( int ) );
	int* sides = malloc( count * sizeof( int ) );
	for ( int i = 0; i < count; ++i )
	{
		handles[i] = b2ParticleSystem_GetParticleHandle( systemId, i );
	}

	for ( int step = 0; step < 120; ++step )
	{
		float x = (float)b2Body_GetPosition( paddleId ).x;
		if ( ( x > 2.5f && speed > 0.0f ) || ( x < -2.5f && speed < 0.0f ) )
		{
			speed = -speed;
			b2Body_SetLinearVelocity( paddleId, (b2Vec2){ speed, 0.0f } );
		}

		const b2Vec2* positions = b2ParticleSystem_GetPositions( systemId );
		for ( int i = 0; i < count; ++i )
		{
			b2Vec2 p = positions[b2ParticleSystem_GetParticleIndex( systemId, handles[i] )];
			sides[i] = p.y > 1.2f ? 0 : ( p.x > x ? 1 : -1 );
		}

		b2World_Step( worldId, 1.0f / 60.0f, 4 );

		x = (float)b2Body_GetPosition( paddleId ).x;
		positions = b2ParticleSystem_GetPositions( systemId );
		for ( int i = 0; i < count; ++i )
		{
			b2Vec2 p = positions[b2ParticleSystem_GetParticleIndex( systemId, handles[i] )];
			if ( p.y > 1.2f )
			{
				continue;
			}

			if ( fabsf( p.x - x ) < halfThickness - B2_LINEAR_SLOP )
			{
				*insideCount += 1;
			}

			int side = p.x > x ? 1 : -1;
			if ( sides[i] != 0 && side != sides[i] )
			{
				crossed += 1;
			}
		}
	}

	free( handles );
	free( sides );
	b2DestroyWorld( worldId );
	return crossed;
}

static int ParticleKinematicPaddleTest( void )
{
	for ( int iterationCount = 1; iterationCount <= 3; iterationCount += 2 )
	{
		float speeds[] = { 2.0f, 6.0f };
		for ( int i = 0; i < 2; ++i )
		{
			int inside = 0;
			int crossed = RunPaddle( iterationCount, speeds[i], &inside );
			printf( "  iterations=%d speed=%g crossed %d inside %d\n", iterationCount, speeds[i], crossed, inside );
			ENSURE( crossed == 0 );
			ENSURE( inside == 0 );
		}
	}

	return 0;
}

// How the determinism scene is stepped
typedef enum StepMode
{
	StepModeScheduler,
	StepModeReversePull,
	StepModeForwardPull,
} StepMode;

// Pull model step that runs the tasks of each batch on this thread, in reverse or forward order
static void StepPull( b2WorldId worldId, float timeStep, int subStepCount, bool reverse )
{
	b2TaskBatch batch = b2World_BeginStep( worldId, timeStep, subStepCount );
	while ( batch.count > 0 )
	{
		for ( int k = 0; k < batch.count; ++k )
		{
			int i = reverse ? batch.count - 1 - k : k;
			batch.tasks[i].fcn( batch.tasks[i].context );
		}

		batch = b2World_ContinueStep( worldId );
	}
}

// A dam break with a few dynamic bodies, hashed after the given steps.
static uint32_t RunParticleScene( int workerCount, int stepCount, int iterationCount, int* stripCount, StepMode mode )
{
	b2WorldDef worldDef = b2DefaultWorldDef();
	worldDef.workerCount = workerCount;
	b2WorldId worldId = b2CreateWorld( &worldDef );

	float halfWidth = 4.0f;
	CreateContainer( worldId, halfWidth, 4.0f );

	b2ParticleSystemDef systemDef = b2DefaultParticleSystemDef();
	systemDef.radius = 0.03f;
	systemDef.iterationCount = iterationCount;
	b2ParticleSystemId systemId = b2CreateParticleSystem( worldId, &systemDef );
	CreateBlock( systemId, (b2Vec2){ -1.5f, 1.5f }, 2.45f, 1.45f );

	b2BodyDef bodyDef = b2DefaultBodyDef();
	bodyDef.type = b2_dynamicBody;
	b2ShapeDef shapeDef = b2DefaultShapeDef();
	shapeDef.density = 0.5f;

	b2BodyId bodyIds[3];
	bodyDef.position = (b2Pos){ 1.0f, 1.0f };
	bodyIds[0] = b2CreateBody( worldId, &bodyDef );
	b2Polygon box = b2MakeBox( 0.3f, 0.2f );
	b2CreatePolygonShape( bodyIds[0], &shapeDef, &box );

	bodyDef.position = (b2Pos){ 2.0f, 2.0f };
	bodyIds[1] = b2CreateBody( worldId, &bodyDef );
	b2Circle circle = { { 0.0f, 0.0f }, 0.25f };
	b2CreateCircleShape( bodyIds[1], &shapeDef, &circle );

	bodyDef.position = (b2Pos){ -2.5f, 3.2f };
	bodyIds[2] = b2CreateBody( worldId, &bodyDef );
	b2Capsule capsule = { { -0.3f, 0.0f }, { 0.3f, 0.0f }, 0.1f };
	b2CreateCapsuleShape( bodyIds[2], &shapeDef, &capsule );

	for ( int i = 0; i < stepCount; ++i )
	{
		if ( mode != StepModeScheduler )
		{
			StepPull( worldId, 1.0f / 60.0f, 4, mode == StepModeReversePull );
		}
		else
		{
			b2World_Step( worldId, 1.0f / 60.0f, 4 );
		}
	}

	// Enough strips for the colored stages to run concurrently
	*stripCount = b2GetParticleSystemFromId( systemId )->strips.count;

	int count = b2ParticleSystem_GetParticleCount( systemId );
	uint32_t hash = B2_HASH_INIT;
	hash = b2Hash( hash, (const uint8_t*)b2ParticleSystem_GetPositions( systemId ), count * (int)sizeof( b2Vec2 ) );
	hash = b2Hash( hash, (const uint8_t*)b2ParticleSystem_GetVelocities( systemId ), count * (int)sizeof( b2Vec2 ) );
	hash = b2Hash( hash, (const uint8_t*)b2ParticleSystem_GetContacts( systemId ),
				   b2ParticleSystem_GetContactCount( systemId ) * (int)sizeof( b2ParticleContact ) );
	for ( int i = 0; i < 3; ++i )
	{
		b2WorldTransform xf = b2Body_GetTransform( bodyIds[i] );
		hash = b2Hash( hash, (const uint8_t*)&xf, sizeof( xf ) );
	}

	b2DestroyWorld( worldId );
	return hash;
}

// Expected hashes of the determinism scene for 1 and 2 iterations, the same on every platform and
// worker count. They depend on the strip partition, so they are only checked for the default target.
#if B2_PARTICLE_STRIP_TARGET == 256
#if defined( BOX2D_DOUBLE_PRECISION )
static const uint32_t ParticleExpectedHashes[2] = { 0x5576A5C0, 0xD6070A32 };
#else
static const uint32_t ParticleExpectedHashes[2] = { 0x765A9E97, 0xCCFDF3BD };
#endif
#define PARTICLE_EXPECTED_HASHES
#endif

// Bitwise determinism across worker counts
static int ParticleDeterminismTest( void )
{
	int stepCount = 200;
	for ( int iterationCount = 1; iterationCount <= 2; ++iterationCount )
	{
		int stripCount = 0;
		uint32_t reference = RunParticleScene( 1, stepCount, iterationCount, &stripCount, StepModeScheduler );
		printf( "  iterations=%d strips=%d hash=0x%08X\n", iterationCount, stripCount, reference );
		ENSURE( stripCount >= 6 );
#if defined( PARTICLE_EXPECTED_HASHES )
		ENSURE( reference == ParticleExpectedHashes[iterationCount - 1] );
#endif

		int workerCounts[] = { 2, 4, 8 };
		for ( int i = 0; i < ARRAY_COUNT( workerCounts ); ++i )
		{
			uint32_t hash = RunParticleScene( workerCounts[i], stepCount, iterationCount, &stripCount, StepModeScheduler );
			if ( hash != reference )
			{
				printf( "  iterations=%d workers=%d hash=0x%08X reference=0x%08X\n", iterationCount, workerCounts[i],
						hash, reference );
			}
			ENSURE( hash == reference );
		}

		// Pull model with the tasks of each batch run in reverse order
		uint32_t hash = RunParticleScene( 4, stepCount, iterationCount, &stripCount, StepModeReversePull );
		if ( hash != reference )
		{
			printf( "  iterations=%d reverse pull hash=0x%08X reference=0x%08X\n", iterationCount, hash, reference );
		}
		ENSURE( hash == reference );

		// Single threaded pull model with the tasks of each batch run in order
		hash = RunParticleScene( 8, stepCount, iterationCount, &stripCount, StepModeForwardPull );
		if ( hash != reference )
		{
			printf( "  iterations=%d forward pull hash=0x%08X reference=0x%08X\n", iterationCount, hash, reference );
		}
		ENSURE( hash == reference );
	}

	return 0;
}

// The particle phase stages one batch of at most workerCount tasks per system and step, whatever the
// number of iterations and stages, so the step stays within the task budget of hosts like enkiTS (128).
static int ParticleTaskBudgetTest( void )
{
	int workerCount = 8;
	b2WorldDef worldDef = b2DefaultWorldDef();
	worldDef.workerCount = workerCount;
	b2WorldId worldId = b2CreateWorld( &worldDef );
	CreateContainer( worldId, 4.0f, 4.0f );

	b2ParticleSystemDef systemDef = b2DefaultParticleSystemDef();
	systemDef.radius = 0.03f;
	systemDef.iterationCount = 8;
	b2ParticleSystemId systemIds[2];
	systemIds[0] = b2CreateParticleSystem( worldId, &systemDef );
	CreateBlock( systemIds[0], (b2Vec2){ -0.5f, 1.9f }, 3.0f, 1.8f );
	ENSURE( b2ParticleSystem_GetParticleCount( systemIds[0] ) >= workerCount * B2_PARTICLE_PARTICLES_PER_TASK );

	// A small second system runs on a single task
	systemDef.iterationCount = 3;
	systemIds[1] = b2CreateParticleSystem( worldId, &systemDef );
	CreateBlock( systemIds[1], (b2Vec2){ 3.3f, 0.5f }, 0.3f, 0.3f );
	ENSURE( b2ParticleSystem_GetParticleCount( systemIds[1] ) < B2_PARTICLE_PARTICLES_PER_TASK );

	b2BodyDef bodyDef = b2DefaultBodyDef();
	bodyDef.type = b2_dynamicBody;
	bodyDef.position = (b2Pos){ 1.0f, 3.9f };
	b2BodyId bodyId = b2CreateBody( worldId, &bodyDef );
	b2ShapeDef shapeDef = b2DefaultShapeDef();
	shapeDef.density = 0.5f;
	b2Polygon box = b2MakeBox( 0.3f, 0.2f );
	b2CreatePolygonShape( bodyId, &shapeDef, &box );

	b2World* world = b2GetWorldFromId( worldId );
	int maxEnqueueCount = 0;
	for ( int i = 0; i < 60; ++i )
	{
		b2World_Step( worldId, 1.0f / 60.0f, 4 );

		// One batch of workerCount tasks for the large system and one task for the small one
		ENSURE( world->particleStepContext.stepTaskCount == workerCount + 1 );

		// The slot array of the batch covers all iterations
		ENSURE( world->particleStepContext.stepInlineSlotCount == 0 );

		b2Counters counters = b2World_GetCounters( worldId );
		maxEnqueueCount = b2MaxInt( maxEnqueueCount, counters.enqueueCount );
	}

	// The whole step, rigid bodies included, stays far below the enkiTS budget of 128
	printf( "  max enqueue count per step %d\n", maxEnqueueCount );
	ENSURE( maxEnqueueCount < 64 );

	b2DestroyWorld( worldId );
	return 0;
}

// Generate a cloud: uniform points, a dense cluster, coincident points and points on cell boundaries.
static void CreateCloud( b2ParticleSystemId systemId, float extent, float diameter, int count, uint32_t seed )
{
	TestRandom random = { seed };
	b2ParticleDef particleDef = b2DefaultParticleDef();
	for ( int i = 0; i < count; ++i )
	{
		int kind = i % 10;
		if ( kind < 6 )
		{
			particleDef.position =
				(b2Vec2){ RandomFloat( &random, -extent, extent ), RandomFloat( &random, -extent, extent ) };
		}
		else if ( kind < 8 )
		{
			particleDef.position = (b2Vec2){ RandomFloat( &random, -3.0f * diameter, 3.0f * diameter ),
											 RandomFloat( &random, 0.0f, 2.0f * diameter ) };
		}
		else if ( kind == 8 )
		{
			// on cell boundaries
			float x = diameter * (float)(int)RandomFloat( &random, -10.0f, 10.0f );
			float y = diameter * (float)(int)RandomFloat( &random, -10.0f, 10.0f );
			particleDef.position = (b2Vec2){ x, y };
		}
		// kind 9 repeats the previous position: coincident particles

		b2ParticleSystem_CreateParticle( systemId, &particleDef );
	}
}

// Run the contact finder of one iteration directly
static void FindContacts( b2WorldId worldId, b2ParticleSystemId systemId )
{
	b2World* world = b2GetWorldFromId( worldId );
	b2ParticleSystem* system = b2GetParticleSystemFromId( systemId );
	b2ParticleStepContext context = { 0 };
	context.world = world;
	context.system = system;

	b2SortParticles( world, system );
	int stripCount = system->strips.count;
	b2FindParticleContactsStage( system, &context, 0, stripCount, 0 );
	b2FindParticleBodyContactsStage( system, &context, 0, stripCount, 0 );
	b2MergeParticleContactsStage( system, &context, 0, stripCount, 0 );
}

static int CheckLayout( b2WorldId worldId, b2ParticleSystemId systemId )
{
	b2World* world = b2GetWorldFromId( worldId );
	B2_UNUSED( world );
	b2ParticleSystem* system = b2GetParticleSystemFromId( systemId );
	ENSURE( b2ValidateParticleLayout( system ) );

	const uint32_t* keys = system->keys;
	int minorBits = system->minorBits;
	int stripCount = system->strips.count;
	for ( int s = 0; s < stripCount; ++s )
	{
		const b2ParticleStrip* strip = system->strips.data + s;

		// all strips but the last hold at least the target
		ENSURE( s == stripCount - 1 || strip->end - strip->start >= B2_PARTICLE_STRIP_TARGET );

		// strips end on a row boundary
		ENSURE( strip->end == system->count ||
				( keys[strip->end] >> minorBits ) != ( keys[strip->end - 1] >> minorBits ) );
	}

	return 0;
}

// Sort invariants: keys non-decreasing, strips hold whole rows, every contact (a, b) has b in the same
// or the next row and in the same or the next strip.
static int ParticleSortTest( void )
{
	b2WorldDef worldDef = b2DefaultWorldDef();
	b2WorldId worldId = b2CreateWorld( &worldDef );
	CreateContainer( worldId, 4.0f, 4.0f );

	b2ParticleSystemId systemId = CreateSystem( worldId, 0.05f );
	CreateCloud( systemId, 3.5f, 0.1f, 8000, 42 );
	FindContacts( worldId, systemId );
	ENSURE( b2GetParticleSystemFromId( systemId )->strips.count > 2 );
	ENSURE( CheckLayout( worldId, systemId ) == 0 );

	// The layout of a stepped system, contacts refer to the last iteration
	CreateBlock( systemId, (b2Vec2){ 0.0f, 2.0f }, 1.0f, 1.0f );
	for ( int i = 0; i < 30; ++i )
	{
		b2World_Step( worldId, 1.0f / 60.0f, 4 );
		ENSURE( CheckLayout( worldId, systemId ) == 0 );
	}

	// Sorting sorted particles is the identity
	int count = b2ParticleSystem_GetParticleCount( systemId );
	b2Vec2* before = malloc( count * sizeof( b2Vec2 ) );
	FindContacts( worldId, systemId );
	memcpy( before, b2ParticleSystem_GetPositions( systemId ), count * sizeof( b2Vec2 ) );
	FindContacts( worldId, systemId );
	ENSURE( memcmp( before, b2ParticleSystem_GetPositions( systemId ), count * sizeof( b2Vec2 ) ) == 0 );
	free( before );

	b2DestroyWorld( worldId );
	return 0;
}

static int CompareWithBruteForce( float radius, float extent, int count, uint32_t seed )
{
	b2WorldDef worldDef = b2DefaultWorldDef();
	b2WorldId worldId = b2CreateWorld( &worldDef );
	b2ParticleSystemId systemId = CreateSystem( worldId, radius );
	float diameter = 2.0f * radius;
	CreateCloud( systemId, extent, diameter, count, seed );

	FindContacts( worldId, systemId );
	ENSURE( CheckLayout( worldId, systemId ) == 0 );

	const b2Vec2* positions = b2ParticleSystem_GetPositions( systemId );
	const uint32_t* flags = b2ParticleSystem_GetFlags( systemId );
	const b2ParticleContact* contacts = b2ParticleSystem_GetContacts( systemId );
	int contactCount = b2ParticleSystem_GetContactCount( systemId );

	// The contacts are emitted in (a, b) lexicographic order. Strictly increasing means no duplicates.
	for ( int k = 1; k < contactCount; ++k )
	{
		const b2ParticleContact* c0 = contacts + k - 1;
		const b2ParticleContact* c1 = contacts + k;
		ENSURE( c0->indexA < c1->indexA || ( c0->indexA == c1->indexA && c0->indexB < c1->indexB ) );
	}

	// O(n^2) reference in the same order, with the same arithmetic
	b2ParticleContact reference;
	int k = 0;
	for ( int a = 0; a < count; ++a )
	{
		for ( int b = a + 1; b < count; ++b )
		{
			if ( b2ParticleContactRun( positions, flags, a, b, b + 1, diameter, &reference ) == 0 )
			{
				continue;
			}

			ENSURE( k < contactCount );
			const b2ParticleContact* contact = contacts + k;
			ENSURE( contact->indexA == reference.indexA && contact->indexB == reference.indexB );
			ENSURE( contact->weight == reference.weight );
			ENSURE( contact->normal.x == reference.normal.x && contact->normal.y == reference.normal.y );
			ENSURE( contact->flags == reference.flags );
			ENSURE( -1e-6f <= contact->weight && contact->weight <= 1.0f );
			k += 1;
		}
	}

	ENSURE( k == contactCount );

	b2DestroyWorld( worldId );
	return 0;
}

// The contact finder misses nothing and emits no duplicates.
static int ParticleContactBruteForceTest( void )
{
	ENSURE( CompareWithBruteForce( 0.1f, 5.0f, 3000, 1 ) == 0 );
	ENSURE( CompareWithBruteForce( 0.05f, 2.0f, 4000, 2 ) == 0 );

	// Far from the system origin, the cells are still exact
	ENSURE( CompareWithBruteForce( 0.01f, 30.0f, 3000, 3 ) == 0 );

	// A huge extent forces the major coordinate to be clamped
	ENSURE( CompareWithBruteForce( 0.0005f, 2000.0f, 3000, 4 ) == 0 );
	return 0;
}

// Body contacts are culled per row against the candidate boxes. Compare each strip with the unculled
// loop over all strip particles and all candidates, which must give the same contacts in the same order.
static int ParticleBodyContactCullingTest( void )
{
	b2WorldDef worldDef = b2DefaultWorldDef();
	b2WorldId worldId = b2CreateWorld( &worldDef );
	CreateContainer( worldId, 4.0f, 4.0f );

	b2BodyDef bodyDef = b2DefaultBodyDef();
	b2ShapeDef shapeDef = b2DefaultShapeDef();
	for ( int i = 0; i < 12; ++i )
	{
		bodyDef.type = i % 3 == 0 ? b2_staticBody : b2_dynamicBody;
		bodyDef.position = (b2Pos){ -3.0f + 0.5f * i, 0.5f + 0.25f * ( i % 5 ) };
		bodyDef.rotation = b2MakeRot( 0.3f * i );
		b2BodyId bodyId = b2CreateBody( worldId, &bodyDef );
		if ( i % 4 == 0 )
		{
			b2Circle circle = { { 0.0f, 0.0f }, 0.2f };
			b2CreateCircleShape( bodyId, &shapeDef, &circle );
		}
		else if ( i % 4 == 1 )
		{
			b2Polygon box = b2MakeBox( 0.3f, 0.1f );
			b2CreatePolygonShape( bodyId, &shapeDef, &box );
		}
		else if ( i % 4 == 2 )
		{
			b2Capsule capsule = { { -0.2f, 0.0f }, { 0.2f, 0.0f }, 0.1f };
			b2CreateCapsuleShape( bodyId, &shapeDef, &capsule );
		}
		else
		{
			b2Segment segment = { { -0.3f, 0.0f }, { 0.3f, 0.1f } };
			b2CreateSegmentShape( bodyId, &shapeDef, &segment );
		}
	}

	b2ParticleSystemId systemId = CreateSystem( worldId, 0.03f );
	CreateCloud( systemId, 3.9f, 0.06f, 20000, 7 );
	FindContacts( worldId, systemId );

	b2World* world = b2GetWorldFromId( worldId );
	b2ParticleSystem* system = b2GetParticleSystemFromId( systemId );
	ENSURE( system->strips.count > 4 );

	const b2Vec2* positions = system->buffers.positions;
	float diameter = system->diameter;
	int total = 0;
	for ( int s = 0; s < system->strips.count; ++s )
	{
		const b2ParticleStrip* strip = system->strips.data + s;
		const b2ParticleStripOutput* output = system->stripOutputs.data + s;
		int k = 0;
		for ( int a = strip->start; a < strip->end; ++a )
		{
			b2Vec2 p = positions[a];
			for ( int c = 0; c < output->candidates.count; ++c )
			{
				const b2ParticleShapeCandidate* candidate = output->candidates.data + c;
				b2AABB cb = candidate->box;
				if ( p.x < cb.lowerBound.x || cb.upperBound.x < p.x || p.y < cb.lowerBound.y || cb.upperBound.y < p.y )
				{
					continue;
				}

				float d;
				b2Vec2 n;
				b2ParticleShapeDistance( world->shapes.data + candidate->shapeId, candidate->transform, p, &d, &n );
				if ( d < diameter )
				{
					ENSURE( k < output->bodyContacts.count );
					const b2ParticleBodyContact* contact = output->bodyContacts.data + k;
					ENSURE( contact->particleIndex == a );
					ENSURE( contact->shapeId.index1 == candidate->shapeId + 1 );
					ENSURE( contact->weight == 1.0f - d * system->inverseDiameter );
					k += 1;
				}
			}
		}

		ENSURE( k == output->bodyContacts.count );
		total += k;
	}

	ENSURE( total > 100 );
	ENSURE( total == b2ParticleSystem_GetBodyContactCount( systemId ) );

	b2DestroyWorld( worldId );
	return 0;
}

static int ParticleShapeDistanceTest( void )
{
	b2WorldDef worldDef = b2DefaultWorldDef();
	b2WorldId worldId = b2CreateWorld( &worldDef );
	b2BodyDef bodyDef = b2DefaultBodyDef();
	b2BodyId bodyId = b2CreateBody( worldId, &bodyDef );
	b2ShapeDef shapeDef = b2DefaultShapeDef();

	b2Circle circle = { { 1.0f, 0.0f }, 0.5f };
	b2ShapeId circleId = b2CreateCircleShape( bodyId, &shapeDef, &circle );
	b2Capsule capsule = { { -1.0f, 0.0f }, { 1.0f, 0.0f }, 0.25f };
	b2ShapeId capsuleId = b2CreateCapsuleShape( bodyId, &shapeDef, &capsule );
	b2Segment segment = { { -1.0f, 0.0f }, { 1.0f, 0.0f } };
	b2ShapeId segmentId = b2CreateSegmentShape( bodyId, &shapeDef, &segment );
	b2Polygon box = b2MakeRoundedBox( 1.0f, 1.0f, 0.1f );
	b2ShapeId boxId = b2CreatePolygonShape( bodyId, &shapeDef, &box );

	b2World* world = b2GetWorldFromId( worldId );
	b2Transform xf = { { 0.0f, 2.0f }, b2MakeRot( 0.5f * B2_PI ) };
	float d;
	b2Vec2 n;

	// circle center at (0, 3)
	b2ParticleShapeDistance( world->shapes.data + circleId.index1 - 1, xf, (b2Vec2){ 0.0f, 4.0f }, &d, &n );
	ENSURE_SMALL( d - 0.5f, 1e-5f );
	ENSURE_SMALL( n.y - 1.0f, 1e-5f );

	// capsule along y from (0, 1) to (0, 3)
	b2ParticleShapeDistance( world->shapes.data + capsuleId.index1 - 1, xf, (b2Vec2){ 1.0f, 2.5f }, &d, &n );
	ENSURE_SMALL( d - 0.75f, 1e-5f );
	ENSURE_SMALL( n.x - 1.0f, 1e-5f );
	b2ParticleShapeDistance( world->shapes.data + capsuleId.index1 - 1, xf, (b2Vec2){ 0.0f, 4.0f }, &d, &n );
	ENSURE_SMALL( d - 0.75f, 1e-5f );
	ENSURE_SMALL( n.y - 1.0f, 1e-5f );

	b2ParticleShapeDistance( world->shapes.data + segmentId.index1 - 1, xf, (b2Vec2){ -0.5f, 2.0f }, &d, &n );
	ENSURE_SMALL( d - 0.5f, 1e-5f );
	ENSURE_SMALL( n.x + 1.0f, 1e-5f );

	// rounded box of half width 1.1 centered at (0, 2)
	b2ParticleShapeDistance( world->shapes.data + boxId.index1 - 1, xf, (b2Vec2){ 2.0f, 2.0f }, &d, &n );
	ENSURE_SMALL( d - 0.9f, 1e-5f );
	ENSURE_SMALL( n.x - 1.0f, 1e-5f );

	// inside: negative distance
	b2ParticleShapeDistance( world->shapes.data + boxId.index1 - 1, xf, (b2Vec2){ 0.0f, 2.8f }, &d, &n );
	ENSURE_SMALL( d + 0.3f, 1e-5f );
	ENSURE_SMALL( n.y - 1.0f, 1e-5f );

	b2DestroyWorld( worldId );
	return 0;
}

// Particles far from the world origin in large world mode use a system origin.
static int ParticleOriginTest( void )
{
	b2WorldDef worldDef = b2DefaultWorldDef();
	b2WorldId worldId = b2CreateWorld( &worldDef );

#if defined( BOX2D_DOUBLE_PRECISION )
	b2Pos origin = { 1.0e7, -3.0e6 };
#else
	b2Pos origin = { 100.0f, -50.0f };
#endif

	// A container and a dynamic box at the origin
	b2BodyDef bodyDef = b2DefaultBodyDef();
	bodyDef.position = origin;
	b2BodyId groundId = b2CreateBody( worldId, &bodyDef );
	b2ShapeDef shapeDef = b2DefaultShapeDef();
	b2Polygon floor = b2MakeOffsetBox( 1.5f, 0.25f, (b2Vec2){ 0.0f, -0.25f }, b2Rot_identity );
	b2Polygon left = b2MakeOffsetBox( 0.25f, 1.0f, (b2Vec2){ -1.25f, 1.0f }, b2Rot_identity );
	b2Polygon right = b2MakeOffsetBox( 0.25f, 1.0f, (b2Vec2){ 1.25f, 1.0f }, b2Rot_identity );
	b2CreatePolygonShape( groundId, &shapeDef, &floor );
	b2CreatePolygonShape( groundId, &shapeDef, &left );
	b2CreatePolygonShape( groundId, &shapeDef, &right );

	bodyDef.type = b2_dynamicBody;
	bodyDef.position = b2OffsetPos( origin, (b2Vec2){ 0.0f, 1.5f } );
	b2BodyId bodyId = b2CreateBody( worldId, &bodyDef );
	shapeDef.density = 0.5f;
	b2Polygon box = b2MakeBox( 0.2f, 0.1f );
	b2CreatePolygonShape( bodyId, &shapeDef, &box );

	b2ParticleSystemDef systemDef = b2DefaultParticleSystemDef();
	systemDef.radius = 0.05f;
	systemDef.origin = origin;
	b2ParticleSystemId systemId = b2CreateParticleSystem( worldId, &systemDef );
	CreateBlock( systemId, (b2Vec2){ 0.0f, 0.5f }, 0.95f, 0.45f );

	for ( int i = 0; i < 240; ++i )
	{
		b2World_Step( worldId, 1.0f / 60.0f, 4 );
	}

	// The particles rest on the floor, relative to the origin
	int count = b2ParticleSystem_GetParticleCount( systemId );
	const b2Vec2* positions = b2ParticleSystem_GetPositions( systemId );
	float minY = FLT_MAX, maxY = -FLT_MAX, minX = FLT_MAX, maxX = -FLT_MAX;
	for ( int i = 0; i < count; ++i )
	{
		minY = b2MinFloat( minY, positions[i].y );
		maxY = b2MaxFloat( maxY, positions[i].y );
		minX = b2MinFloat( minX, positions[i].x );
		maxX = b2MaxFloat( maxX, positions[i].x );
	}

	if ( minY < -0.1f || maxY > 1.0f )
	{
		printf( "  x [%g %g] y [%g %g]\n", minX, maxX, minY, maxY );
	}

	ENSURE( minY > -0.1f && maxY < 1.0f );
	ENSURE( minX > -1.1f && maxX < 1.1f );

	// The box floats
	b2Vec2 boxPosition = b2SubPos( b2Body_GetPosition( bodyId ), origin );
	ENSURE( boxPosition.y > 0.3f && boxPosition.y < 1.0f );

	ENSURE( b2ParticleSystem_GetBodyContactCount( systemId ) > 0 );

	b2DestroyWorld( worldId );
	return 0;
}

int ParticleTest( void )
{
	RUN_SUBTEST( ParticleLifecycleTest );
	RUN_SUBTEST( ParticleShapeDistanceTest );
	RUN_SUBTEST( ParticleSortTest );
	RUN_SUBTEST( ParticlePermutationTest );
	RUN_SUBTEST( ParticleContactBruteForceTest );
	RUN_SUBTEST( ParticleBodyContactCullingTest );
	RUN_SUBTEST( ParticlePoolTest );
	RUN_SUBTEST( ParticleBodyCouplingTest );
	RUN_SUBTEST( ParticleTunnelTest );
	RUN_SUBTEST( ParticleWaveMachineTest );
	RUN_SUBTEST( ParticleDynamicCupTest );
	RUN_SUBTEST( ParticleKinematicPaddleTest );
	RUN_SUBTEST( ParticleOriginTest );
	RUN_SUBTEST( ParticleDeterminismTest );
	RUN_SUBTEST( ParticleTaskBudgetTest );
	return 0;
}
