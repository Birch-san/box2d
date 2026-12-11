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

// Tests of gum (b2_gumParticle) and adhesion (b2_adhesiveParticle), which are not LiquidFun features.

static void GumStep( b2WorldId worldId, int count )
{
	for ( int i = 0; i < count; ++i )
	{
		b2World_Step( worldId, 1.0f / 60.0f, 4 );
	}
}

static bool GumAllFinite( b2ParticleSystemId systemId )
{
	int count = b2ParticleSystem_GetParticleCount( systemId );
	const b2Vec2* p = b2ParticleSystem_GetPositions( systemId );
	const b2Vec2* v = b2ParticleSystem_GetVelocities( systemId );
	for ( int i = 0; i < count; ++i )
	{
		if ( b2IsValidVec2( p[i] ) == false || b2IsValidVec2( v[i] ) == false )
		{
			return false;
		}
	}
	return true;
}

static b2ParticleGroupId GumBlock( b2ParticleSystemId systemId, b2Vec2 center, float halfWidth, float halfHeight,
								   uint32_t flags )
{
	b2Polygon box = b2MakeBox( halfWidth, halfHeight );
	b2ParticleGroupDef groupDef = b2DefaultParticleGroupDef();
	groupDef.shape = b2MakeProxy( box.vertices, box.count, 0.0f );
	groupDef.position = center;
	groupDef.flags = flags;
	return b2CreateParticleGroup( systemId, &groupDef );
}

static float MeanRestLength( b2ParticleSystemId systemId )
{
	int bondCount = b2ParticleSystem_GetGumBondCount( systemId );
	const b2ParticlePair* bonds = b2ParticleSystem_GetGumBonds( systemId );
	double sum = 0.0;
	for ( int k = 0; k < bondCount; ++k )
	{
		sum += bonds[k].distance;
	}
	return bondCount > 0 ? (float)( sum / bondCount ) : 0.0f;
}

// Bonds are normalized, refer to live gum particles, have rest lengths in range and no particle has more
// than the maximum number of bonds. Returns the largest bond count of a particle.
static int CheckGumBonds( b2ParticleSystemId systemId )
{
	int count = b2ParticleSystem_GetParticleCount( systemId );
	int bondCount = b2ParticleSystem_GetGumBondCount( systemId );
	const b2ParticlePair* bonds = b2ParticleSystem_GetGumBonds( systemId );
	const uint32_t* flags = b2ParticleSystem_GetFlags( systemId );
	float diameter = 2.0f * b2ParticleSystem_GetRadius( systemId );
	int* bondsPerParticle = calloc( count > 0 ? count : 1, sizeof( int ) );
	int maxCount = 0;
	for ( int k = 0; k < bondCount; ++k )
	{
		const b2ParticlePair* bond = bonds + k;
		if ( bond->indexA < 0 || bond->indexA >= bond->indexB || bond->indexB >= count )
		{
			free( bondsPerParticle );
			return -1;
		}
		if ( ( flags[bond->indexA] & flags[bond->indexB] & b2_gumParticle ) == 0 ||
			 ( bond->flags & b2_gumParticle ) == 0 )
		{
			free( bondsPerParticle );
			return -2;
		}
		if ( bond->distance < 0.5f * diameter * 0.999f || bond->distance > 1.5f * diameter * 1.001f )
		{
			free( bondsPerParticle );
			return -3;
		}

		// No duplicates: bonds are few per particle, a quadratic check is fine for the test sizes
		for ( int j = 0; j < k; ++j )
		{
			if ( bonds[j].indexA == bond->indexA && bonds[j].indexB == bond->indexB )
			{
				free( bondsPerParticle );
				return -4;
			}
		}

		maxCount = b2MaxInt( maxCount, ++bondsPerParticle[bond->indexA] );
		maxCount = b2MaxInt( maxCount, ++bondsPerParticle[bond->indexB] );
	}
	free( bondsPerParticle );
	return maxCount;
}

static int FindRoot( int* parent, int i )
{
	while ( parent[i] != i )
	{
		parent[i] = parent[parent[i]];
		i = parent[i];
	}
	return i;
}

// Groups (gum bonds) and spring pairs. Spring pairs are the same with and without the gum flag, gum is
// pre-bonded to its neighbours including the lattice diagonals, bonds survive sorting and are removed
// with their particles or when the gum flag is cleared.
static int ParticleGumGroupTest( void )
{
	b2WorldDef worldDef = b2DefaultWorldDef();
	b2WorldId worldId = b2CreateWorld( &worldDef );
	b2ParticleSystemDef systemDef = b2DefaultParticleSystemDef();
	systemDef.radius = 0.05f;
	b2ParticleSystemId systemId = b2CreateParticleSystem( worldId, &systemDef );

	ENSURE( b2ParticleSystem_GetGumStrength( systemId ) == 0.25f );
	ENSURE( b2ParticleSystem_GetGumMaxBonds( systemId ) == 8 );
	b2ParticleSystem_SetGumMaxBonds( systemId, 40 );
	ENSURE( b2ParticleSystem_GetGumMaxBonds( systemId ) == B2_PARTICLE_GUM_MAX_BONDS );
	b2ParticleSystem_SetGumMaxBonds( systemId, 8 );
	b2ParticleSystem_SetGumPlasticity( systemId, 3.0f );
	ENSURE( b2ParticleSystem_GetGumPlasticity( systemId ) == 3.0f );
	b2ParticleSystem_SetGumPlasticity( systemId, 2.0f );

	// Spring pairs do not change with the gum flag
	GumBlock( systemId, (b2Vec2){ -2.0f, 1.0f }, 0.3f, 0.3f, b2_springParticle );
	int springPairs = b2ParticleSystem_GetPairCount( systemId );
	b2ParticlePair* reference = malloc( springPairs * sizeof( b2ParticlePair ) );
	memcpy( reference, b2ParticleSystem_GetPairs( systemId ), springPairs * sizeof( b2ParticlePair ) );
	ENSURE( b2ParticleSystem_GetGumBondCount( systemId ) == 0 );
	int springCount = b2ParticleSystem_GetParticleCount( systemId );

	b2ParticleGroupId both =
		GumBlock( systemId, (b2Vec2){ -2.0f, 1.0f }, 0.3f, 0.3f, b2_springParticle | b2_gumParticle );
	int pairCount = b2ParticleSystem_GetPairCount( systemId );
	ENSURE( pairCount == 2 * springPairs );
	const b2ParticlePair* pairs = b2ParticleSystem_GetPairs( systemId );
	for ( int i = 0; i < springPairs; ++i )
	{
		ENSURE( pairs[springPairs + i].indexA == reference[i].indexA + springCount );
		ENSURE( pairs[springPairs + i].indexB == reference[i].indexB + springCount );
		ENSURE( pairs[springPairs + i].distance == reference[i].distance );
		ENSURE( ( pairs[springPairs + i].flags & ~(uint32_t)b2_gumParticle ) == reference[i].flags );
	}
	free( reference );

	// Gum is pre-bonded to the 8 lattice neighbours, so it has more bonds than spring pairs
	int bothBonds = b2ParticleSystem_GetGumBondCount( systemId );
	ENSURE( bothBonds > springPairs + springPairs / 2 );
	ENSURE( CheckGumBonds( systemId ) == 8 );

	// A water group gets no bonds, a gum group does
	GumBlock( systemId, (b2Vec2){ 0.0f, 1.0f }, 0.3f, 0.3f, b2_waterParticle );
	ENSURE( b2ParticleSystem_GetGumBondCount( systemId ) == bothBonds );
	b2ParticleGroupId gumId = GumBlock( systemId, (b2Vec2){ 2.0f, 1.0f }, 0.3f, 0.3f, b2_gumParticle );
	ENSURE( b2ParticleSystem_GetGumBondCount( systemId ) == 2 * bothBonds );

	// Sorting and stepping keeps the bonds valid
	for ( int i = 0; i < 30; ++i )
	{
		GumStep( worldId, 1 );
		ENSURE( CheckGumBonds( systemId ) >= 0 );
		ENSURE( CheckGumBonds( systemId ) <= 8 );
	}
	ENSURE( GumAllFinite( systemId ) );
	int bondCount = b2ParticleSystem_GetGumBondCount( systemId );
	ENSURE( bondCount >= 2 * bothBonds - 4 );

	// Destroying a group removes its bonds
	b2DestroyParticleGroup( both );
	GumStep( worldId, 1 );
	ENSURE( CheckGumBonds( systemId ) >= 0 );
	int remaining = b2ParticleSystem_GetGumBondCount( systemId );
	ENSURE( remaining > 0 && remaining < bondCount );

	// Clearing the gum flag dissolves the bonds
	int count = b2ParticleSystem_GetParticleCount( systemId );
	const int* groups = b2ParticleSystem_GetGroupIndices( systemId );
	for ( int i = 0; i < count; ++i )
	{
		if ( groups[i] == gumId.index1 - 1 )
		{
			b2ParticleSystem_SetParticleFlags( systemId, i, b2_waterParticle );
		}
	}
	GumStep( worldId, 1 );
	ENSURE( b2ParticleSystem_GetGumBondCount( systemId ) == 0 );

	b2DestroyWorld( worldId );
	return 0;
}

// A gum strand (a bar between two blocks) pulled at both ends: the rest lengths creep, the bar thins and
// finally breaks into two pieces.
static int ParticleGumStrandTest( void )
{
	b2WorldDef worldDef = b2DefaultWorldDef();
	worldDef.gravity = b2Vec2_zero;
	b2WorldId worldId = b2CreateWorld( &worldDef );
	b2ParticleSystemDef systemDef = b2DefaultParticleSystemDef();
	systemDef.radius = 0.05f;
	b2ParticleSystemId systemId = b2CreateParticleSystem( worldId, &systemDef );

	b2ParticleGroupId bar = GumBlock( systemId, b2Vec2_zero, 0.45f, 0.1f, b2_gumParticle );
	b2Polygon end = b2MakeBox( 0.15f, 0.25f );
	b2ParticleGroupDef groupDef = b2DefaultParticleGroupDef();
	groupDef.shape = b2MakeProxy( end.vertices, end.count, 0.0f );
	groupDef.flags = b2_gumParticle;
	groupDef.groupId = bar;
	groupDef.position = (b2Vec2){ -0.6f, 0.0f };
	b2CreateParticleGroup( systemId, &groupDef );
	groupDef.position = (b2Vec2){ 0.6f, 0.0f };
	b2CreateParticleGroup( systemId, &groupDef );

	// The outer columns are kinematic handles (wall particles moved by hand)
	int count = b2ParticleSystem_GetParticleCount( systemId );
	void** userData = b2ParticleSystem_GetParticleUserData( systemId );
	const b2Vec2* p = b2ParticleSystem_GetPositions( systemId );
	for ( int i = 0; i < count; ++i )
	{
		intptr_t tag = p[i].x < -0.68f ? 1 : ( p[i].x > 0.68f ? 2 : 0 );
		userData[i] = (void*)tag;
		if ( tag != 0 )
		{
			b2ParticleSystem_SetParticleFlags( systemId, i, b2_gumParticle | b2_wallParticle );
		}
	}

	float initialRest = MeanRestLength( systemId );
	float initialWidth = 0.0f;
	float maxRest = 0.0f, minWidth = FLT_MAX;
	float speed = 0.5f;
	int breakStep = -1;
	int* parent = malloc( count * sizeof( int ) );
	for ( int step = 0; step < 480 && breakStep < 0; ++step )
	{
		b2Vec2* positions = b2ParticleSystem_GetMutablePositions( systemId );
		userData = b2ParticleSystem_GetParticleUserData( systemId );
		for ( int i = 0; i < count; ++i )
		{
			intptr_t tag = (intptr_t)userData[i];
			positions[i].x += tag == 1 ? -speed / 60.0f : ( tag == 2 ? speed / 60.0f : 0.0f );
		}

		GumStep( worldId, 1 );
		ENSURE( b2ParticleSystem_GetParticleCount( systemId ) == count );

		// Width of the bar at its middle
		p = b2ParticleSystem_GetPositions( systemId );
		float lower = FLT_MAX, upper = -FLT_MAX;
		for ( int i = 0; i < count; ++i )
		{
			if ( fabsf( p[i].x ) < 0.05f )
			{
				lower = b2MinFloat( lower, p[i].y );
				upper = b2MaxFloat( upper, p[i].y );
			}
		}
		if ( step == 0 )
		{
			initialWidth = upper - lower;
		}
		else if ( upper > lower )
		{
			minWidth = b2MinFloat( minWidth, upper - lower );
		}
		maxRest = b2MaxFloat( maxRest, MeanRestLength( systemId ) );

		// Broken when no chain of bonds connects the handles
		for ( int i = 0; i < count; ++i )
		{
			parent[i] = i;
		}
		const b2ParticlePair* bonds = b2ParticleSystem_GetGumBonds( systemId );
		for ( int k = 0; k < b2ParticleSystem_GetGumBondCount( systemId ); ++k )
		{
			int ra = FindRoot( parent, bonds[k].indexA );
			int rb = FindRoot( parent, bonds[k].indexB );
			parent[ra] = rb;
		}
		// Connected if any left handle particle shares the component of a right handle particle
		userData = b2ParticleSystem_GetParticleUserData( systemId );
		int rightRoot = -1;
		for ( int i = 0; i < count && rightRoot < 0; ++i )
		{
			if ( (intptr_t)userData[i] == 2 )
			{
				rightRoot = FindRoot( parent, i );
			}
		}
		bool connected = false;
		for ( int i = 0; i < count && connected == false; ++i )
		{
			connected = (intptr_t)userData[i] == 1 && FindRoot( parent, i ) == rightRoot;
		}
		if ( connected == false )
		{
			breakStep = step;
		}
	}
	free( parent );

	printf( "  strand: rest %.4f -> %.4f, width %.3f -> %.3f, broke after %.2f s\n", initialRest, maxRest, initialWidth,
			minWidth, breakStep / 60.0f );
	ENSURE( maxRest > 1.25f * initialRest );
	ENSURE( minWidth < 0.6f * initialWidth );
	ENSURE( breakStep > 60 && breakStep < 420 );
	ENSURE( CheckGumBonds( systemId ) >= 0 );
	ENSURE( GumAllFinite( systemId ) );

	b2DestroyWorld( worldId );
	return 0;
}

// Two gum blobs collide and fuse: bonds form between them and they move together
static int ParticleGumFuseTest( void )
{
	b2WorldDef worldDef = b2DefaultWorldDef();
	worldDef.gravity = b2Vec2_zero;
	b2WorldId worldId = b2CreateWorld( &worldDef );
	b2ParticleSystemDef systemDef = b2DefaultParticleSystemDef();
	systemDef.radius = 0.05f;
	b2ParticleSystemId systemId = b2CreateParticleSystem( worldId, &systemDef );

	b2Vec2 origin = b2Vec2_zero;
	b2ParticleGroupDef groupDef = b2DefaultParticleGroupDef();
	groupDef.shape = b2MakeProxy( &origin, 1, 0.25f );
	groupDef.flags = b2_gumParticle;
	groupDef.position = (b2Vec2){ -0.4f, 0.0f };
	groupDef.linearVelocity = (b2Vec2){ 0.5f, 0.0f };
	b2ParticleGroupId groupA = b2CreateParticleGroup( systemId, &groupDef );
	groupDef.position = (b2Vec2){ 0.4f, 0.05f };
	groupDef.linearVelocity = (b2Vec2){ -0.5f, 0.0f };
	b2ParticleGroupId groupB = b2CreateParticleGroup( systemId, &groupDef );
	int initialBonds = b2ParticleSystem_GetGumBondCount( systemId );

	GumStep( worldId, 180 );

	const int* groups = b2ParticleSystem_GetGroupIndices( systemId );
	const b2ParticlePair* bonds = b2ParticleSystem_GetGumBonds( systemId );
	int bondCount = b2ParticleSystem_GetGumBondCount( systemId );
	int crossing = 0;
	for ( int k = 0; k < bondCount; ++k )
	{
		crossing += groups[bonds[k].indexA] != groups[bonds[k].indexB];
	}

	b2Vec2 va = b2ParticleGroup_GetLinearVelocity( groupA );
	b2Vec2 vb = b2ParticleGroup_GetLinearVelocity( groupB );
	float separation = b2Distance( b2ParticleGroup_GetCenter( groupA ), b2ParticleGroup_GetCenter( groupB ) );
	printf( "  fuse: bonds %d -> %d, between blobs %d, separation %.3f, relative speed %.4f\n", initialBonds, bondCount,
			crossing, separation, b2Distance( va, vb ) );
	ENSURE( bondCount > initialBonds );
	ENSURE( crossing >= 4 );
	ENSURE( separation < 0.6f );
	ENSURE( b2Distance( va, vb ) < 0.1f );
	ENSURE( CheckGumBonds( systemId ) >= 0 );

	b2DestroyWorld( worldId );
	return 0;
}

typedef struct CeilingResult
{
	float holdCenter;
	int holdContacts;
	float peelCenter;
	int peelContacts;
} CeilingResult;

// A gum blob under a static ceiling, then pulled down with the given acceleration (in addition to gravity)
static CeilingResult RunCeiling( uint32_t flags, int iterationCount, float pullAcceleration )
{
	b2WorldDef worldDef = b2DefaultWorldDef();
	b2WorldId worldId = b2CreateWorld( &worldDef );
	b2BodyDef bodyDef = b2DefaultBodyDef();
	b2BodyId groundId = b2CreateBody( worldId, &bodyDef );
	b2ShapeDef shapeDef = b2DefaultShapeDef();
	b2Polygon ceiling = b2MakeOffsetBox( 1.0f, 0.1f, (b2Vec2){ 0.0f, 1.1f }, b2Rot_identity );
	b2CreatePolygonShape( groundId, &shapeDef, &ceiling );

	b2ParticleSystemDef systemDef = b2DefaultParticleSystemDef();
	systemDef.radius = 0.05f;
	systemDef.iterationCount = iterationCount;
	b2ParticleSystemId systemId = b2CreateParticleSystem( worldId, &systemDef );

	// 7 columns and 5 rows, the top row touches the ceiling
	b2ParticleGroupId groupId = GumBlock( systemId, (b2Vec2){ 0.0f, 0.81f }, 0.25f, 0.15f, flags );

	CeilingResult result = { 0 };
	GumStep( worldId, 180 );
	result.holdCenter = b2ParticleGroup_GetCenter( groupId ).y;
	result.holdContacts = b2ParticleSystem_GetBodyContactCount( systemId );

	for ( int i = 0; i < 60; ++i )
	{
		float mass = b2ParticleGroup_GetMass( groupId );
		b2ParticleGroup_ApplyForce( groupId, (b2Vec2){ 0.0f, -pullAcceleration * mass } );
		GumStep( worldId, 1 );
	}
	result.peelCenter = b2ParticleGroup_GetCenter( groupId ).y;
	result.peelContacts = b2ParticleSystem_GetBodyContactCount( systemId );

	b2DestroyWorld( worldId );
	return result;
}

// A gum blob sticks to the underside of a static box with any number of iterations and peels off when
// pulled hard enough. The pull that peels it is the same for all iteration counts. Without the adhesive
// flag it falls.
static int ParticleAdhesionCeilingTest( void )
{
	uint32_t sticky = b2_gumParticle | b2_adhesiveParticle;
	CeilingResult plain = RunCeiling( b2_gumParticle, 1, 0.0f );
	printf( "  ceiling without adhesion: center %.3f\n", plain.holdCenter );
	ENSURE( plain.holdCenter < 0.0f );

	int iterations[] = { 1, 3, 8 };
	for ( int i = 0; i < 3; ++i )
	{
		// 35 particles, 7 touch: 7 * 200 m/s^2 holds 35 particles at 40 m/s^2 but not at 70 m/s^2
		CeilingResult hold = RunCeiling( sticky, iterations[i], 20.0f );
		CeilingResult peel = RunCeiling( sticky, iterations[i], 60.0f );
		printf( "  ceiling, %d iterations: center %.3f (%d contacts), pulled by 3 g %.3f (%d), by 7 g %.3f (%d)\n",
				iterations[i], hold.holdCenter, hold.holdContacts, hold.peelCenter, hold.peelContacts, peel.peelCenter,
				peel.peelContacts );
		ENSURE( hold.holdCenter > 0.6f && hold.holdContacts >= 7 );
		ENSURE( hold.peelCenter > 0.5f && hold.peelContacts >= 7 );
		ENSURE( peel.peelCenter < 0.0f && peel.peelContacts == 0 );
	}

	return 0;
}

static float RunReaction( uint32_t flags, float* momentumError )
{
	b2WorldDef worldDef = b2DefaultWorldDef();
	worldDef.gravity = b2Vec2_zero;
	b2WorldId worldId = b2CreateWorld( &worldDef );
	b2BodyDef bodyDef = b2DefaultBodyDef();
	bodyDef.type = b2_dynamicBody;
	bodyDef.position = (b2Pos){ 0.0f, 0.5f };
	b2BodyId bodyId = b2CreateBody( worldId, &bodyDef );
	b2ShapeDef shapeDef = b2DefaultShapeDef();
	b2Polygon box = b2MakeBox( 0.5f, 0.25f );
	b2CreatePolygonShape( bodyId, &shapeDef, &box );

	b2ParticleSystemDef systemDef = b2DefaultParticleSystemDef();
	systemDef.radius = 0.05f;
	b2ParticleSystemId systemId = b2CreateParticleSystem( worldId, &systemDef );
	b2Polygon slab = b2MakeBox( 0.4f, 0.1f );
	b2ParticleGroupDef groupDef = b2DefaultParticleGroupDef();
	groupDef.shape = b2MakeProxy( slab.vertices, slab.count, 0.0f );
	groupDef.flags = flags;
	groupDef.position = (b2Vec2){ 0.0f, 0.1f };
	groupDef.linearVelocity = (b2Vec2){ 0.0f, -1.0f };
	b2ParticleGroupId groupId = b2CreateParticleGroup( systemId, &groupDef );

	float p0 = b2ParticleGroup_GetMass( groupId ) * b2ParticleGroup_GetLinearVelocity( groupId ).y;
	GumStep( worldId, 60 );
	float vy = b2Body_GetLinearVelocity( bodyId ).y;
	float p1 = b2ParticleGroup_GetMass( groupId ) * b2ParticleGroup_GetLinearVelocity( groupId ).y +
			   b2Body_GetMass( bodyId ) * vy;
	*momentumError = fabsf( p1 - p0 ) / fabsf( p0 );

	b2DestroyWorld( worldId );
	return vy;
}

// Adhesive particles moving away from a dynamic body drag it along: the reaction reaches the body and
// momentum is conserved
static int ParticleAdhesionReactionTest( void )
{
	float errorSticky = 0.0f, errorPlain = 0.0f;
	float sticky = RunReaction( b2_gumParticle | b2_adhesiveParticle, &errorSticky );
	float plain = RunReaction( b2_gumParticle, &errorPlain );
	printf( "  body velocity with adhesion %.4f (momentum error %.4f), without %.4f\n", sticky, errorSticky, plain );
	ENSURE( sticky < -0.2f );
	ENSURE( errorSticky < 0.02f );
	ENSURE( fabsf( plain ) < 0.01f );
	return 0;
}

static void HashGumSystem( uint32_t* hash, b2ParticleSystemId systemId )
{
	int count = b2ParticleSystem_GetParticleCount( systemId );
	*hash = b2Hash( *hash, (const uint8_t*)b2ParticleSystem_GetPositions( systemId ), count * (int)sizeof( b2Vec2 ) );
	*hash = b2Hash( *hash, (const uint8_t*)b2ParticleSystem_GetVelocities( systemId ), count * (int)sizeof( b2Vec2 ) );
	*hash = b2Hash( *hash, (const uint8_t*)b2ParticleSystem_GetFlags( systemId ), count * (int)sizeof( uint32_t ) );
	*hash = b2Hash( *hash, (const uint8_t*)b2ParticleSystem_GetPairs( systemId ),
					b2ParticleSystem_GetPairCount( systemId ) * (int)sizeof( b2ParticlePair ) );
	*hash = b2Hash( *hash, (const uint8_t*)b2ParticleSystem_GetGumBonds( systemId ),
					b2ParticleSystem_GetGumBondCount( systemId ) * (int)sizeof( b2ParticlePair ) );
	*hash = b2Hash( *hash, (const uint8_t*)b2ParticleSystem_GetContacts( systemId ),
					b2ParticleSystem_GetContactCount( systemId ) * (int)sizeof( b2ParticleContact ) );
}

typedef enum GumStepMode
{
	GumStepScheduler,
	GumStepReversePull,
	GumStepForwardPull,
} GumStepMode;

// A scene with gum, gum + springs, adhesive mud and water, a kinematic foot pulling gum strings, a
// ceiling blob and dynamic boxes. About 7000 particles, so 8 workers get 6 tasks.
static uint32_t RunGumScene( int workerCount, int iterationCount, GumStepMode mode, int* stripCount, int* bondCount,
							 int* inlineSlots, int* particleCount )
{
	b2WorldDef worldDef = b2DefaultWorldDef();
	worldDef.workerCount = workerCount;
	b2WorldId worldId = b2CreateWorld( &worldDef );

	b2BodyDef bodyDef = b2DefaultBodyDef();
	b2BodyId groundId = b2CreateBody( worldId, &bodyDef );
	b2ShapeDef shapeDef = b2DefaultShapeDef();
	b2Polygon walls[] = {
		b2MakeOffsetBox( 3.25f, 0.25f, (b2Vec2){ 0.0f, -0.25f }, b2Rot_identity ),
		b2MakeOffsetBox( 0.25f, 2.5f, (b2Vec2){ -3.25f, 2.0f }, b2Rot_identity ),
		b2MakeOffsetBox( 0.25f, 2.5f, (b2Vec2){ 3.25f, 2.0f }, b2Rot_identity ),
		b2MakeOffsetBox( 0.8f, 0.1f, (b2Vec2){ -2.0f, 3.1f }, b2Rot_identity ),
	};
	for ( int i = 0; i < 4; ++i )
	{
		b2CreatePolygonShape( groundId, &shapeDef, walls + i );
	}

	bodyDef.type = b2_kinematicBody;
	bodyDef.position = (b2Pos){ 0.8f, 1.3f };
	b2BodyId footId = b2CreateBody( worldId, &bodyDef );
	b2Polygon foot = b2MakeRoundedBox( 0.4f, 0.1f, 0.03f );
	b2CreatePolygonShape( footId, &shapeDef, &foot );

	bodyDef.type = b2_dynamicBody;
	b2BodyId boxIds[2];
	b2Polygon box = b2MakeBox( 0.2f, 0.2f );
	shapeDef.density = 2.0f;
	for ( int i = 0; i < 2; ++i )
	{
		bodyDef.position = (b2Pos){ -1.0f + 3.0f * i, 1.5f };
		boxIds[i] = b2CreateBody( worldId, &bodyDef );
		b2CreatePolygonShape( boxIds[i], &shapeDef, &box );
	}

	b2ParticleSystemDef systemDef = b2DefaultParticleSystemDef();
	systemDef.radius = 0.02f;
	systemDef.iterationCount = iterationCount;
	b2ParticleSystemId systemId = b2CreateParticleSystem( worldId, &systemDef );

	uint32_t gum = b2_gumParticle | b2_adhesiveParticle;
	b2ParticleGroupDef groupDef = b2DefaultParticleGroupDef();
	b2Polygon ceilingBlob = b2MakeBox( 0.5f, 0.2f );
	groupDef.shape = b2MakeProxy( ceilingBlob.vertices, ceilingBlob.count, 0.0f );
	groupDef.position = (b2Vec2){ -2.0f, 2.6f };
	groupDef.linearVelocity = (b2Vec2){ 0.0f, 3.0f };
	groupDef.flags = gum;
	b2CreateParticleGroup( systemId, &groupDef );

	GumBlock( systemId, (b2Vec2){ 0.8f, 0.12f }, 0.7f, 0.12f, gum );
	GumBlock( systemId, (b2Vec2){ -1.0f, 0.1f }, 0.4f, 0.1f, b2_gumParticle );
	GumBlock( systemId, (b2Vec2){ -2.5f, 0.6f }, 0.3f, 0.3f, b2_gumParticle | b2_springParticle );
	GumBlock( systemId, (b2Vec2){ 2.4f, 1.2f }, 0.6f, 1.2f, b2_waterParticle );

	b2Vec2 origin = b2Vec2_zero;
	groupDef.shape = b2MakeProxy( &origin, 1, 0.7f );
	groupDef.position = (b2Vec2){ -0.3f, 2.2f };
	groupDef.linearVelocity = (b2Vec2){ 0.5f, -1.0f };
	groupDef.flags = b2_gumParticle | b2_viscousParticle;
	b2CreateParticleGroup( systemId, &groupDef );

	b2Polygon mud = b2MakeBox( 0.25f, 0.4f );
	groupDef.shape = b2MakeProxy( mud.vertices, mud.count, 0.0f );
	groupDef.position = (b2Vec2){ 2.6f, 3.2f };
	groupDef.linearVelocity = (b2Vec2){ 3.0f, 0.0f };
	groupDef.flags = b2_adhesiveParticle | b2_viscousParticle;
	b2CreateParticleGroup( systemId, &groupDef );

	*inlineSlots = 0;
	float omega = 0.5f * B2_PI;
	for ( int step = 0; step < 150; ++step )
	{
		float time = step / 60.0f;
		b2Body_SetLinearVelocity( footId, (b2Vec2){ 0.0f, -0.55f * omega * sinf( omega * time ) } );

		if ( mode == GumStepScheduler )
		{
			b2World_Step( worldId, 1.0f / 60.0f, 4 );
		}
		else
		{
			b2TaskBatch batch = b2World_BeginStep( worldId, 1.0f / 60.0f, 4 );
			while ( batch.count > 0 )
			{
				for ( int k = 0; k < batch.count; ++k )
				{
					int i = mode == GumStepReversePull ? batch.count - 1 - k : k;
					batch.tasks[i].fcn( batch.tasks[i].context );
				}
				batch = b2World_ContinueStep( worldId );
			}
		}

		*inlineSlots += b2GetWorldFromId( worldId )->particleStepContext.stepInlineSlotCount;
	}

	*stripCount = b2GetParticleSystemFromId( systemId )->strips.count;
	*bondCount = b2ParticleSystem_GetGumBondCount( systemId );
	*particleCount = b2ParticleSystem_GetParticleCount( systemId );

	uint32_t hash = B2_HASH_INIT;
	HashGumSystem( &hash, systemId );
	for ( int i = 0; i < 2; ++i )
	{
		b2WorldTransform xf = b2Body_GetTransform( boxIds[i] );
		hash = b2Hash( hash, (const uint8_t*)&xf, sizeof( xf ) );
	}

	b2DestroyWorld( worldId );
	return hash;
}

// Expected hashes of the gum scene for 1 and 2 iterations, for the default strip target
#if B2_PARTICLE_STRIP_TARGET == 256
#if defined( BOX2D_DOUBLE_PRECISION )
static const uint32_t GumExpectedHashes[2] = { 0x5D1DFB37, 0x9007969A };
#else
static const uint32_t GumExpectedHashes[2] = { 0x0272E47E, 0xF0C6416A };
#endif
#define GUM_EXPECTED_HASHES
#endif

// Gum and adhesion are bitwise deterministic across worker counts and task orders
static int ParticleGumDeterminismTest( void )
{
	for ( int iterationCount = 1; iterationCount <= 2; ++iterationCount )
	{
		int stripCount = 0, bondCount = 0, inlineSlots = 0, particleCount = 0;
		uint32_t reference =
			RunGumScene( 1, iterationCount, GumStepScheduler, &stripCount, &bondCount, &inlineSlots, &particleCount );
		printf( "  iterations=%d particles=%d strips=%d bonds=%d workers=1 hash=0x%08X\n", iterationCount,
				particleCount, stripCount, bondCount, reference );
		ENSURE( stripCount >= 8 );
		ENSURE( bondCount > 1000 );
#if defined( GUM_EXPECTED_HASHES )
		ENSURE( reference == GumExpectedHashes[iterationCount - 1] );
#endif

		int workerCounts[] = { 2, 4, 8 };
		for ( int i = 0; i < 3; ++i )
		{
			uint32_t hash = RunGumScene( workerCounts[i], iterationCount, GumStepScheduler, &stripCount, &bondCount,
										 &inlineSlots, &particleCount );
			printf( "  iterations=%d workers=%d hash=0x%08X\n", iterationCount, workerCounts[i], hash );
			ENSURE( hash == reference );
			ENSURE( inlineSlots == 0 );
		}

		uint32_t hash =
			RunGumScene( 4, iterationCount, GumStepReversePull, &stripCount, &bondCount, &inlineSlots, &particleCount );
		printf( "  iterations=%d reverse pull hash=0x%08X\n", iterationCount, hash );
		ENSURE( hash == reference );

		hash =
			RunGumScene( 8, iterationCount, GumStepForwardPull, &stripCount, &bondCount, &inlineSlots, &particleCount );
		printf( "  iterations=%d forward pull hash=0x%08X\n", iterationCount, hash );
		ENSURE( hash == reference );
	}
	return 0;
}

int ParticleGumTest( void )
{
	RUN_SUBTEST( ParticleGumGroupTest );
	RUN_SUBTEST( ParticleGumStrandTest );
	RUN_SUBTEST( ParticleGumFuseTest );
	RUN_SUBTEST( ParticleAdhesionCeilingTest );
	RUN_SUBTEST( ParticleAdhesionReactionTest );
	RUN_SUBTEST( ParticleGumDeterminismTest );
	return 0;
}
