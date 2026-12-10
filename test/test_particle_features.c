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

// Tests of the LiquidFun features of M2. Each test checks the characteristic effect of a feature.

typedef struct FeatureRandom
{
	uint32_t state;
} FeatureRandom;

static float FeatureRandomFloat( FeatureRandom* random, float lower, float upper )
{
	random->state = 1664525u * random->state + 1013904223u;
	float unit = (float)( random->state >> 8 ) * ( 1.0f / 16777216.0f );
	return lower + ( upper - lower ) * unit;
}

static b2BodyId MakeContainer( b2WorldId worldId, float halfWidth, float height )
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

static b2ParticleSystemId MakeSystem( b2WorldId worldId, float radius )
{
	b2ParticleSystemDef systemDef = b2DefaultParticleSystemDef();
	systemDef.radius = radius;
	return b2CreateParticleSystem( worldId, &systemDef );
}

static b2ParticleGroupId MakeBlock( b2ParticleSystemId systemId, b2Vec2 center, float halfWidth, float halfHeight,
									uint32_t flags, uint32_t groupFlags )
{
	b2Polygon box = b2MakeBox( halfWidth, halfHeight );
	b2ParticleGroupDef groupDef = b2DefaultParticleGroupDef();
	groupDef.shape = b2MakeProxy( box.vertices, box.count, 0.0f );
	groupDef.position = center;
	groupDef.flags = flags;
	groupDef.groupFlags = groupFlags;
	return b2CreateParticleGroup( systemId, &groupDef );
}

static void Step( b2WorldId worldId, int count )
{
	for ( int i = 0; i < count; ++i )
	{
		b2World_Step( worldId, 1.0f / 60.0f, 4 );
	}
}

static bool AllFinite( b2ParticleSystemId systemId )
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

typedef struct GroupBox
{
	b2AABB box;
	b2Vec2 centroid;
	float maxRadius;
	int count;
} GroupBox;

static GroupBox MeasureGroup( b2ParticleSystemId systemId, b2ParticleGroupId groupId )
{
	GroupBox result = { { { FLT_MAX, FLT_MAX }, { -FLT_MAX, -FLT_MAX } }, { 0.0f, 0.0f }, 0.0f, 0 };
	int count = b2ParticleSystem_GetParticleCount( systemId );
	const b2Vec2* p = b2ParticleSystem_GetPositions( systemId );
	const int* groups = b2ParticleSystem_GetGroupIndices( systemId );
	int groupIndex = groupId.index1 - 1;
	for ( int i = 0; i < count; ++i )
	{
		if ( groups[i] != groupIndex )
		{
			continue;
		}
		result.box.lowerBound = b2Min( result.box.lowerBound, p[i] );
		result.box.upperBound = b2Max( result.box.upperBound, p[i] );
		result.centroid = b2Add( result.centroid, p[i] );
		result.count += 1;
	}

	if ( result.count > 0 )
	{
		result.centroid = b2MulSV( 1.0f / result.count, result.centroid );
	}

	for ( int i = 0; i < count; ++i )
	{
		if ( groups[i] == groupIndex )
		{
			result.maxRadius = b2MaxFloat( result.maxRadius, b2Distance( p[i], result.centroid ) );
		}
	}

	return result;
}

// Every scene of the samples app steps 200 frames without asserts and stays finite
static int ParticleSceneTest( void )
{
	size_t byteCount = b2GetByteCount();
	for ( int type = 0; type < e_particleSceneCount; ++type )
	{
		b2WorldDef worldDef = b2DefaultWorldDef();
		worldDef.workerCount = 2;
		b2WorldId worldId = b2CreateWorld( &worldDef );
		ParticleScene scene;
		CreateParticleScene( &scene, worldId, (ParticleSceneType)type );
		ENSURE( b2ParticleSystem_IsValid( scene.systemId ) );

		for ( int i = 0; i < 200; ++i )
		{
			UpdateParticleScene( &scene, 1.0f / 60.0f );
			b2World_Step( worldId, 1.0f / 60.0f, 4 );
		}

		ENSURE( AllFinite( scene.systemId ) );
		printf( "  %-16s particles %5d pairs %5d triads %5d contacts %6d\n",
				GetParticleSceneName( (ParticleSceneType)type ), b2ParticleSystem_GetParticleCount( scene.systemId ),
				b2ParticleSystem_GetPairCount( scene.systemId ), b2ParticleSystem_GetTriadCount( scene.systemId ),
				b2ParticleSystem_GetContactCount( scene.systemId ) );
		b2DestroyWorld( worldId );
		ENSURE( b2GetByteCount() == byteCount );
	}
	return 0;
}

// An elastic block keeps its shape on the floor, a water block spreads
static float RunElasticDrop( uint32_t flags, int* triadCount )
{
	b2WorldDef worldDef = b2DefaultWorldDef();
	b2WorldId worldId = b2CreateWorld( &worldDef );
	MakeContainer( worldId, 3.0f, 4.0f );
	b2ParticleSystemId systemId = MakeSystem( worldId, 0.05f );
	b2ParticleGroupId groupId = MakeBlock( systemId, (b2Vec2){ 0.0f, 1.0f }, 0.4f, 0.4f, flags, 0 );
	*triadCount = b2ParticleSystem_GetTriadCount( systemId );
	Step( worldId, 180 );
	GroupBox box = MeasureGroup( systemId, groupId );
	b2DestroyWorld( worldId );
	return box.box.upperBound.y - box.box.lowerBound.y;
}

static int ParticleElasticTest( void )
{
	int elasticTriads = 0, waterTriads = 0;
	float elasticHeight = RunElasticDrop( b2_elasticParticle, &elasticTriads );
	float waterHeight = RunElasticDrop( b2_waterParticle, &waterTriads );
	printf( "  elastic height %g triads %d, water height %g\n", elasticHeight, elasticTriads, waterHeight );
	ENSURE( elasticTriads > 0 && waterTriads == 0 );
	ENSURE( elasticHeight > 0.5f );
	ENSURE( waterHeight < 0.3f );
	return 0;
}

// Spring pairs keep their particles within a bounded distance of the rest distance
static int ParticleSpringTest( void )
{
	b2WorldDef worldDef = b2DefaultWorldDef();
	b2WorldId worldId = b2CreateWorld( &worldDef );
	MakeContainer( worldId, 3.0f, 4.0f );
	b2ParticleSystemId systemId = MakeSystem( worldId, 0.05f );
	b2ParticleGroupId groupId = MakeBlock( systemId, (b2Vec2){ 0.0f, 1.5f }, 0.4f, 0.2f, b2_springParticle, 0 );
	int pairCount = b2ParticleSystem_GetPairCount( systemId );
	ENSURE( pairCount > 0 );

	// Pairs are made from contacts: neighbors on the lattice
	const b2ParticlePair* pairs = b2ParticleSystem_GetPairs( systemId );
	for ( int i = 0; i < pairCount; ++i )
	{
		ENSURE( pairs[i].indexA < pairs[i].indexB );
		ENSURE( pairs[i].distance < 0.1f );
		ENSURE( pairs[i].flags & b2_springParticle );
		ENSURE( pairs[i].strength == 1.0f );
	}

	Step( worldId, 180 );

	pairs = b2ParticleSystem_GetPairs( systemId );
	ENSURE( b2ParticleSystem_GetPairCount( systemId ) == pairCount );
	const b2Vec2* p = b2ParticleSystem_GetPositions( systemId );
	float maxRatio = 0.0f;
	for ( int i = 0; i < pairCount; ++i )
	{
		ENSURE( pairs[i].indexA < pairs[i].indexB );
		float d = b2Distance( p[pairs[i].indexA], p[pairs[i].indexB] );
		maxRatio = b2MaxFloat( maxRatio, fabsf( d / pairs[i].distance - 1.0f ) );
	}

	GroupBox box = MeasureGroup( systemId, groupId );
	printf( "  spring pairs %d max stretch %g height %g\n", pairCount, maxRatio,
			box.box.upperBound.y - box.box.lowerBound.y );
	ENSURE( maxRatio < 0.5f );
	ENSURE( box.box.upperBound.y - box.box.lowerBound.y > 0.15f );
	b2DestroyWorld( worldId );
	return 0;
}

// A rigid group keeps pairwise distances, follows its transform and has LiquidFun aggregates
static int ParticleRigidTest( void )
{
	b2WorldDef worldDef = b2DefaultWorldDef();
	b2WorldId worldId = b2CreateWorld( &worldDef );
	b2BodyId groundId = MakeContainer( worldId, 3.0f, 4.0f );
	b2ShapeDef shapeDef = b2DefaultShapeDef();
	b2Polygon ramp = b2MakeOffsetBox( 2.0f, 0.1f, (b2Vec2){ 0.0f, 0.8f }, b2MakeRot( -0.3f ) );
	b2CreatePolygonShape( groundId, &shapeDef, &ramp );

	b2ParticleSystemId systemId = MakeSystem( worldId, 0.05f );
	b2Vec2 origin = b2Vec2_zero;
	b2ParticleGroupDef groupDef = b2DefaultParticleGroupDef();
	groupDef.shape = b2MakeProxy( &origin, 1, 0.3f );
	groupDef.position = (b2Vec2){ -0.5f, 2.0f };
	groupDef.groupFlags = b2_rigidParticleGroup;
	b2ParticleGroupId groupId = b2CreateParticleGroup( systemId, &groupDef );

	// Water to interact with
	MakeBlock( systemId, (b2Vec2){ 1.5f, 2.5f }, 0.5f, 0.3f, b2_waterParticle, 0 );

	int count = b2ParticleGroup_GetParticleCount( groupId );
	ENSURE( count > 20 );

	// The rigid group particles are the first particles before the first step
	int* handles = malloc( count * sizeof( int ) );
	b2Vec2* initial = malloc( count * sizeof( b2Vec2 ) );
	for ( int i = 0; i < count; ++i )
	{
		ENSURE( B2_ID_EQUALS( b2ParticleSystem_GetParticleGroup( systemId, i ), groupId ) );
		handles[i] = b2ParticleSystem_GetParticleHandle( systemId, i );
		initial[i] = b2ParticleSystem_GetPositions( systemId )[i];
	}

	b2Transform xf0 = b2ParticleGroup_GetTransform( groupId );
	float centerY0 = b2ParticleGroup_GetCenter( groupId ).y;

	Step( worldId, 120 );

	const b2Vec2* p = b2ParticleSystem_GetPositions( systemId );
	b2Transform xf = b2ParticleGroup_GetTransform( groupId );
	float maxDistanceError = 0.0f;
	float maxTransformError = 0.0f;
	for ( int i = 0; i < count; ++i )
	{
		int a = b2ParticleSystem_GetParticleIndex( systemId, handles[i] );
		ENSURE( a != B2_NULL_INDEX );
		b2Vec2 expected = b2TransformPoint( xf, b2InvTransformPoint( xf0, initial[i] ) );
		maxTransformError = b2MaxFloat( maxTransformError, b2Distance( expected, p[a] ) );
		for ( int j = i + 1; j < count; j += 7 )
		{
			int b = b2ParticleSystem_GetParticleIndex( systemId, handles[j] );
			float d0 = b2Distance( initial[i], initial[j] );
			float d1 = b2Distance( p[a], p[b] );
			maxDistanceError = b2MaxFloat( maxDistanceError, fabsf( d1 - d0 ) );
		}
	}

	// LiquidFun UpdateStatistics, by brute force
	float m = b2GetParticleMass( b2GetParticleSystemFromId( systemId ) );
	const b2Vec2* v = b2ParticleSystem_GetVelocities( systemId );
	float mass = 0.0f;
	b2Vec2 center = b2Vec2_zero, linearVelocity = b2Vec2_zero;
	for ( int i = 0; i < count; ++i )
	{
		int a = b2ParticleSystem_GetParticleIndex( systemId, handles[i] );
		mass += m;
		center = b2MulAdd( center, m, p[a] );
		linearVelocity = b2MulAdd( linearVelocity, m, v[a] );
	}
	center = b2MulSV( 1.0f / mass, center );
	linearVelocity = b2MulSV( 1.0f / mass, linearVelocity );
	float inertia = 0.0f, angularVelocity = 0.0f;
	for ( int i = 0; i < count; ++i )
	{
		int a = b2ParticleSystem_GetParticleIndex( systemId, handles[i] );
		b2Vec2 rp = b2Sub( p[a], center );
		b2Vec2 rv = b2Sub( v[a], linearVelocity );
		inertia += m * b2Dot( rp, rp );
		angularVelocity += m * b2Cross( rp, rv );
	}
	angularVelocity /= inertia;

	printf( "  rigid count %d distance error %g transform error %g center y %g -> %g angle %g\n", count,
			maxDistanceError, maxTransformError, centerY0, b2ParticleGroup_GetCenter( groupId ).y,
			b2Rot_GetAngle( xf.q ) );

	ENSURE( maxDistanceError < 1e-3f );
	ENSURE( maxTransformError < 2e-3f );
	ENSURE_SMALL( b2ParticleGroup_GetMass( groupId ) - mass, 1e-4f );
	ENSURE_SMALL( b2ParticleGroup_GetInertia( groupId ) - inertia, 1e-4f );
	ENSURE_SMALL( b2Distance( b2ParticleGroup_GetCenter( groupId ), center ), 1e-4f );
	ENSURE_SMALL( b2Distance( b2ParticleGroup_GetLinearVelocity( groupId ), linearVelocity ), 1e-4f );
	ENSURE_SMALL( b2ParticleGroup_GetAngularVelocity( groupId ) - angularVelocity, 1e-3f );

	// It fell onto the ramp and rolled
	ENSURE( b2ParticleGroup_GetCenter( groupId ).y < centerY0 - 0.3f );
	ENSURE( fabsf( b2Rot_GetAngle( xf.q ) ) > 0.05f );

	free( handles );
	free( initial );
	b2DestroyWorld( worldId );
	return 0;
}

// A rigid circle falls on a ramp. A far away wall particle makes the particle bounds tall or wide,
// which flips the major axis of the grid and so the particle order. The rotation the circle picks up on
// the impacts must not depend on it (rigid damping visits body contacts in a grid independent order).
static float RunRigidRamp( b2Vec2 wallPosition, int* majorAxis, b2Vec2* center )
{
	b2WorldDef worldDef = b2DefaultWorldDef();
	b2WorldId worldId = b2CreateWorld( &worldDef );
	b2BodyDef bodyDef = b2DefaultBodyDef();
	b2BodyId groundId = b2CreateBody( worldId, &bodyDef );
	b2ShapeDef shapeDef = b2DefaultShapeDef();
	b2Polygon ground = b2MakeOffsetBox( 5.0f, 0.25f, (b2Vec2){ 0.0f, -0.25f }, b2Rot_identity );
	b2CreatePolygonShape( groundId, &shapeDef, &ground );
	b2Polygon ramp = b2MakeOffsetBox( 2.0f, 0.1f, (b2Vec2){ 0.0f, 0.8f }, b2MakeRot( -0.3f ) );
	b2CreatePolygonShape( groundId, &shapeDef, &ramp );

	b2ParticleSystemId systemId = MakeSystem( worldId, 0.05f );
	b2Vec2 origin = b2Vec2_zero;
	b2ParticleGroupDef groupDef = b2DefaultParticleGroupDef();
	groupDef.shape = b2MakeProxy( &origin, 1, 0.3f );
	groupDef.position = (b2Vec2){ -0.5f, 2.0f };
	groupDef.groupFlags = b2_rigidParticleGroup;
	b2ParticleGroupId groupId = b2CreateParticleGroup( systemId, &groupDef );

	b2ParticleDef particleDef = b2DefaultParticleDef();
	particleDef.flags = b2_wallParticle;
	particleDef.position = wallPosition;
	b2ParticleSystem_CreateParticle( systemId, &particleDef );

	Step( worldId, 120 );

	*majorAxis = b2GetParticleSystemFromId( systemId )->majorAxis;
	*center = b2ParticleGroup_GetCenter( groupId );
	float angle = b2Rot_GetAngle( b2ParticleGroup_GetTransform( groupId ).q );
	b2DestroyWorld( worldId );
	return angle;
}

static int ParticleRigidOrderTest( void )
{
	int axisWide, axisTall;
	b2Vec2 centerWide, centerTall;
	float angleWide = RunRigidRamp( (b2Vec2){ 40.0f, 1.0f }, &axisWide, &centerWide );
	float angleTall = RunRigidRamp( (b2Vec2){ -0.5f, 40.0f }, &axisTall, &centerTall );
	printf( "  angle wide %g tall %g (LiquidFun 0.333), center wide %g %g tall %g %g\n", angleWide, angleTall, centerWide.x,
			centerWide.y, centerTall.x, centerTall.y );
	ENSURE( axisWide == 0 && axisTall == 1 );
	ENSURE( fabsf( angleWide - angleTall ) < 0.02f );
	ENSURE( b2Distance( centerWide, centerTall ) < 0.02f );
	ENSURE( 0.2f < angleWide && angleWide < 0.45f );
	return 0;
}

// Viscosity reduces the relative velocity in a sheared block faster than water
static float RunShear( uint32_t flags )
{
	b2WorldDef worldDef = b2DefaultWorldDef();
	worldDef.gravity = b2Vec2_zero;
	b2WorldId worldId = b2CreateWorld( &worldDef );
	b2ParticleSystemId systemId = MakeSystem( worldId, 0.05f );
	MakeBlock( systemId, (b2Vec2){ 0.0f, 0.0f }, 0.5f, 0.5f, flags, 0 );

	int count = b2ParticleSystem_GetParticleCount( systemId );
	const b2Vec2* p = b2ParticleSystem_GetPositions( systemId );
	b2Vec2* v = b2ParticleSystem_GetMutableVelocities( systemId );
	for ( int i = 0; i < count; ++i )
	{
		v[i] = (b2Vec2){ p[i].y > 0.0f ? 1.0f : -1.0f, 0.0f };
	}

	Step( worldId, 20 );

	count = b2ParticleSystem_GetParticleCount( systemId );
	const b2Vec2* velocities = b2ParticleSystem_GetVelocities( systemId );
	float meanSpeed = 0.0f;
	for ( int i = 0; i < count; ++i )
	{
		meanSpeed += fabsf( velocities[i].x );
	}
	b2DestroyWorld( worldId );
	return meanSpeed / count;
}

static int ParticleViscousTest( void )
{
	float viscous = RunShear( b2_viscousParticle );
	float water = RunShear( b2_waterParticle );
	printf( "  shear speed viscous %g water %g\n", viscous, water );
	ENSURE( 1.0f - viscous > 3.0f * ( 1.0f - water ) );
	return 0;
}

// Two particles closer than the stride: powder and repulsive particles push apart, water does not
// (its pressure is zero below the minimum weight)
static float RunPair( uint32_t flags, bool sameGroup )
{
	b2WorldDef worldDef = b2DefaultWorldDef();
	worldDef.gravity = b2Vec2_zero;
	b2WorldId worldId = b2CreateWorld( &worldDef );
	b2ParticleSystemId systemId = MakeSystem( worldId, 0.05f );
	b2Vec2 points[2] = { { 0.0f, 0.0f }, { 0.03f, 0.0f } };
	b2ParticleGroupDef groupDef = b2DefaultParticleGroupDef();
	groupDef.flags = flags;
	if ( sameGroup )
	{
		groupDef.positions = points;
		groupDef.positionCount = 2;
		b2CreateParticleGroup( systemId, &groupDef );
	}
	else
	{
		groupDef.positions = points;
		groupDef.positionCount = 1;
		b2CreateParticleGroup( systemId, &groupDef );
		groupDef.positions = points + 1;
		b2CreateParticleGroup( systemId, &groupDef );
	}

	Step( worldId, 10 );
	const b2Vec2* p = b2ParticleSystem_GetPositions( systemId );
	float d = b2Distance( p[0], p[1] );
	b2DestroyWorld( worldId );
	return d;
}

static int ParticlePowderRepulsiveTest( void )
{
	float powder = RunPair( b2_powderParticle, true );
	float water = RunPair( b2_waterParticle, true );
	float repulsiveSame = RunPair( b2_repulsiveParticle, true );
	float repulsiveOther = RunPair( b2_repulsiveParticle, false );
	printf( "  distance powder %g water %g repulsive same group %g other group %g\n", powder, water, repulsiveSame,
			repulsiveOther );
	ENSURE( powder > 0.075f );
	ENSURE( water < 0.05f );
	ENSURE( repulsiveOther > 0.075f );
	ENSURE( repulsiveSame < 0.05f );
	return 0;
}

// Surface tension rounds the corners of a square blob in zero gravity
static float RunBlob( uint32_t flags, float* initialRadius )
{
	b2WorldDef worldDef = b2DefaultWorldDef();
	worldDef.gravity = b2Vec2_zero;
	b2WorldId worldId = b2CreateWorld( &worldDef );
	b2ParticleSystemId systemId = MakeSystem( worldId, 0.05f );
	b2ParticleGroupId groupId = MakeBlock( systemId, (b2Vec2){ 0.0f, 0.0f }, 0.4f, 0.4f, flags, 0 );
	*initialRadius = MeasureGroup( systemId, groupId ).maxRadius;
	Step( worldId, 60 );
	float radius = MeasureGroup( systemId, groupId ).maxRadius;
	b2DestroyWorld( worldId );
	return radius;
}

static int ParticleTensileTest( void )
{
	float initial;
	float tensile = RunBlob( b2_tensileParticle, &initial );
	float water = RunBlob( b2_waterParticle, &initial );
	printf( "  blob max radius initial %g tensile %g water %g\n", initial, tensile, water );
	ENSURE( tensile < 0.95f * initial );
	ENSURE( water > 0.98f * initial );
	return 0;
}

// Static pressure particles are less compressed at the bottom of a column than water
static float RunColumn( uint32_t flags, float* meanHeight )
{
	b2WorldDef worldDef = b2DefaultWorldDef();
	b2WorldId worldId = b2CreateWorld( &worldDef );
	MakeContainer( worldId, 0.5f, 4.0f );
	b2ParticleSystemId systemId = MakeSystem( worldId, 0.05f );
	MakeBlock( systemId, (b2Vec2){ 0.0f, 1.5f }, 0.48f, 1.45f, flags, 0 );
	Step( worldId, 240 );
	int count = b2ParticleSystem_GetParticleCount( systemId );
	const float* weights = b2ParticleSystem_GetWeights( systemId );
	const b2Vec2* p = b2ParticleSystem_GetPositions( systemId );
	float maxWeight = 0.0f;
	*meanHeight = 0.0f;
	for ( int i = 0; i < count; ++i )
	{
		maxWeight = b2MaxFloat( maxWeight, weights[i] );
		*meanHeight += p[i].y;
	}
	*meanHeight /= count;
	ENSURE( AllFinite( systemId ) );
	b2DestroyWorld( worldId );
	return maxWeight;
}

static int ParticleStaticPressureTest( void )
{
	float staticHeight, waterHeight;
	float staticWeight = RunColumn( b2_staticPressureParticle, &staticHeight );
	float waterWeight = RunColumn( b2_waterParticle, &waterHeight );
	printf( "  column max weight static %g water %g, mean height static %g water %g\n", staticWeight, waterWeight,
			staticHeight, waterHeight );
	ENSURE( staticHeight > waterHeight );
	ENSURE( staticWeight < waterWeight );
	return 0;
}

// Color mixing conserves the color sums and mixes the colors of touching mixing particles only
static int ParticleColorMixingTest( void )
{
	b2WorldDef worldDef = b2DefaultWorldDef();
	b2WorldId worldId = b2CreateWorld( &worldDef );
	MakeContainer( worldId, 1.0f, 4.0f );
	b2ParticleSystemId systemId = MakeSystem( worldId, 0.05f );

	b2Polygon box = b2MakeBox( 0.45f, 0.5f );
	b2ParticleGroupDef groupDef = b2DefaultParticleGroupDef();
	groupDef.shape = b2MakeProxy( box.vertices, box.count, 0.0f );
	groupDef.flags = b2_colorMixingParticle;
	groupDef.position = (b2Vec2){ -0.5f, 0.55f };
	groupDef.color = (b2ParticleColor){ 200, 0, 0, 255 };
	b2CreateParticleGroup( systemId, &groupDef );
	groupDef.position = (b2Vec2){ 0.5f, 0.55f };
	groupDef.color = (b2ParticleColor){ 0, 0, 200, 255 };
	b2CreateParticleGroup( systemId, &groupDef );

	// A plain block above does not mix
	groupDef.flags = b2_waterParticle;
	groupDef.position = (b2Vec2){ 0.0f, 2.0f };
	groupDef.color = (b2ParticleColor){ 0, 255, 0, 255 };
	b2CreateParticleGroup( systemId, &groupDef );

	int count = b2ParticleSystem_GetParticleCount( systemId );
	long sumR0 = 0, sumB0 = 0;
	const b2ParticleColor* colors = b2ParticleSystem_GetColors( systemId );
	for ( int i = 0; i < count; ++i )
	{
		sumR0 += colors[i].r;
		sumB0 += colors[i].b;
	}

	Step( worldId, 120 );

	colors = b2ParticleSystem_GetColors( systemId );
	const uint32_t* flags = b2ParticleSystem_GetFlags( systemId );
	long sumR = 0, sumB = 0;
	int mixed = 0;
	for ( int i = 0; i < count; ++i )
	{
		sumR += colors[i].r;
		sumB += colors[i].b;
		if ( flags[i] & b2_colorMixingParticle )
		{
			ENSURE( colors[i].g == 0 );
			if ( colors[i].r != 0 && colors[i].b != 0 )
			{
				mixed += 1;
			}
		}
		else
		{
			ENSURE( colors[i].r == 0 && colors[i].g == 255 && colors[i].b == 0 );
		}
	}

	printf( "  color sums r %ld -> %ld, b %ld -> %ld, mixed %d of %d\n", sumR0, sumR, sumB0, sumB, mixed, count );
	ENSURE( sumR == sumR0 && sumB == sumB0 );
	ENSURE( mixed > 50 );
	b2DestroyWorld( worldId );
	return 0;
}

// Barrier particles stop fast water that passes through plain wall particles
static int RunBarrier( uint32_t wallFlags )
{
	b2WorldDef worldDef = b2DefaultWorldDef();
	worldDef.gravity = b2Vec2_zero;
	b2WorldId worldId = b2CreateWorld( &worldDef );
	b2ParticleSystemId systemId = MakeSystem( worldId, 0.05f );

	b2Vec2 points[80];
	for ( int i = 0; i < 80; ++i )
	{
		points[i] = (b2Vec2){ 0.0f, -2.0f + 0.05f * i };
	}

	b2ParticleGroupDef groupDef = b2DefaultParticleGroupDef();
	groupDef.positions = points;
	groupDef.positionCount = 80;
	groupDef.flags = wallFlags;
	b2CreateParticleGroup( systemId, &groupDef );

	// Sparse fast particles in their own group
	FeatureRandom random = { 3 };
	b2Vec2 water[200];
	for ( int i = 0; i < 200; ++i )
	{
		water[i] = (b2Vec2){ FeatureRandomFloat( &random, -1.5f, -0.3f ), FeatureRandomFloat( &random, -1.5f, 1.5f ) };
	}
	groupDef = b2DefaultParticleGroupDef();
	groupDef.positions = water;
	groupDef.positionCount = 200;
	groupDef.linearVelocity = (b2Vec2){ 6.0f, 0.0f };
	b2CreateParticleGroup( systemId, &groupDef );

	int pairs = b2ParticleSystem_GetPairCount( systemId );
	Step( worldId, 60 );

	int count = b2ParticleSystem_GetParticleCount( systemId );
	const b2Vec2* p = b2ParticleSystem_GetPositions( systemId );
	const uint32_t* flags = b2ParticleSystem_GetFlags( systemId );
	int crossed = 0;
	for ( int i = 0; i < count; ++i )
	{
		if ( ( flags[i] & b2_wallParticle ) == 0 && p[i].x > 0.0f )
		{
			crossed += 1;
		}
	}

	printf( "  wall flags 0x%x pairs %d crossed %d\n", wallFlags, pairs, crossed );
	b2DestroyWorld( worldId );
	return crossed;
}

static int ParticleBarrierTest( void )
{
	int barrier = RunBarrier( b2_wallParticle | b2_barrierParticle );
	int wall = RunBarrier( b2_wallParticle );
	ENSURE( barrier == 0 );
	ENSURE( wall > 0 );
	return 0;
}

// Reactive particles make pairs once, then lose the reactive flag
static int ParticleReactiveTest( void )
{
	b2WorldDef worldDef = b2DefaultWorldDef();
	worldDef.gravity = b2Vec2_zero;
	b2WorldId worldId = b2CreateWorld( &worldDef );
	b2ParticleSystemId systemId = MakeSystem( worldId, 0.05f );

	b2ParticleDef particleDef = b2DefaultParticleDef();
	particleDef.flags = b2_springParticle | b2_reactiveParticle;
	particleDef.position = (b2Vec2){ 0.0f, 0.0f };
	b2ParticleSystem_CreateParticle( systemId, &particleDef );
	particleDef.position = (b2Vec2){ 0.07f, 0.0f };
	b2ParticleSystem_CreateParticle( systemId, &particleDef );

	// Not connectable: water
	particleDef.flags = b2_reactiveParticle;
	particleDef.position = (b2Vec2){ 2.0f, 0.0f };
	b2ParticleSystem_CreateParticle( systemId, &particleDef );
	particleDef.position = (b2Vec2){ 2.07f, 0.0f };
	b2ParticleSystem_CreateParticle( systemId, &particleDef );

	ENSURE( b2ParticleSystem_GetPairCount( systemId ) == 0 );
	Step( worldId, 1 );
	ENSURE( b2ParticleSystem_GetPairCount( systemId ) == 1 );
	ENSURE( ( b2ParticleSystem_GetAllParticleFlags( systemId ) & b2_reactiveParticle ) == 0 );
	const b2ParticlePair* pair = b2ParticleSystem_GetPairs( systemId );
	ENSURE_SMALL( pair->distance - 0.07f, 1e-5f );

	// Pulled apart, the spring pulls back
	b2ParticleSystem_SetParticleVelocity( systemId, pair->indexA, (b2Vec2){ -1.0f, 0.0f } );
	Step( worldId, 30 );
	pair = b2ParticleSystem_GetPairs( systemId );
	const b2Vec2* p = b2ParticleSystem_GetPositions( systemId );
	float d = b2Distance( p[pair->indexA], p[pair->indexB] );
	printf( "  reactive pair distance %g\n", d );
	ENSURE( d < 0.2f );
	b2DestroyWorld( worldId );
	return 0;
}

// Solid groups get a depth and eject other particles
static float RunIntruder( uint32_t groupFlags, float* maxDepth )
{
	b2WorldDef worldDef = b2DefaultWorldDef();
	worldDef.gravity = b2Vec2_zero;
	b2WorldId worldId = b2CreateWorld( &worldDef );
	b2ParticleSystemId systemId = MakeSystem( worldId, 0.05f );
	b2ParticleGroupId solidId = MakeBlock( systemId, (b2Vec2){ 0.0f, 0.0f }, 0.5f, 0.5f, b2_waterParticle, groupFlags );
	ENSURE( b2ParticleGroup_GetFlags( solidId ) == groupFlags );

	// An intruder inside the block
	b2ParticleDef particleDef = b2DefaultParticleDef();
	particleDef.position = (b2Vec2){ 0.25f, 0.01f };
	b2ParticleSystem_CreateParticle( systemId, &particleDef );
	int handle = b2ParticleSystem_GetParticleHandle( systemId, b2ParticleSystem_GetParticleCount( systemId ) - 1 );

	Step( worldId, 1 );

	b2ParticleSystem* system = b2GetParticleSystemFromId( systemId );
	*maxDepth = 0.0f;
	if ( groupFlags & b2_solidParticleGroup )
	{
		ENSURE( system->buffers.depths != NULL );
		int count = b2ParticleSystem_GetParticleCount( systemId );
		float minDepth = FLT_MAX;
		const int* groups = b2ParticleSystem_GetGroupIndices( systemId );
		for ( int i = 0; i < count; ++i )
		{
			if ( groups[i] == solidId.index1 - 1 )
			{
				minDepth = b2MinFloat( minDepth, system->buffers.depths[i] );
				*maxDepth = b2MaxFloat( *maxDepth, system->buffers.depths[i] );
			}
		}
		ENSURE( minDepth == 0.0f );
	}

	int index = b2ParticleSystem_GetParticleIndex( systemId, handle );
	float speed = b2Length( b2ParticleSystem_GetVelocities( systemId )[index] );
	b2DestroyWorld( worldId );
	return speed;
}

static int ParticleSolidTest( void )
{
	float maxDepth, ignore;
	float solid = RunIntruder( b2_solidParticleGroup, &maxDepth );
	float plain = RunIntruder( 0, &ignore );

	// LiquidFun: depth max 0.4495, intruder speed after one step 2.63
	printf( "  solid depth max %g, intruder speed solid %g plain %g\n", maxDepth, solid, plain );
	ENSURE( maxDepth > 0.4f && maxDepth < 0.5f );
	ENSURE( solid > 2.0f * plain );
	return 0;
}

// Lifetimes destroy particles on schedule, and the oldest particles are destroyed first when full
static int ParticleLifetimeTest( void )
{
	b2WorldDef worldDef = b2DefaultWorldDef();
	worldDef.gravity = b2Vec2_zero;
	b2WorldId worldId = b2CreateWorld( &worldDef );
	b2ParticleSystemId systemId = MakeSystem( worldId, 0.05f );

	b2ParticleDef particleDef = b2DefaultParticleDef();
	for ( int i = 0; i < 20; ++i )
	{
		particleDef.position = (b2Vec2){ 0.2f * i, 0.0f };
		particleDef.lifetime = i < 10 ? 0.5f : 0.0f;
		particleDef.userData = (void*)(intptr_t)( i + 1 );
		b2ParticleSystem_CreateParticle( systemId, &particleDef );
	}

	ENSURE( b2ParticleSystem_GetParticleLifetime( systemId, 0 ) > 0.45f );
	ENSURE( b2ParticleSystem_GetParticleLifetime( systemId, 15 ) <= 0.0f );

	Step( worldId, 25 );
	ENSURE( b2ParticleSystem_GetParticleCount( systemId ) == 20 );
	Step( worldId, 10 );
	ENSURE( b2ParticleSystem_GetParticleCount( systemId ) == 10 );
	void** userData = b2ParticleSystem_GetParticleUserData( systemId );
	for ( int i = 0; i < 10; ++i )
	{
		ENSURE( (intptr_t)userData[i] > 10 );
	}

	// As LiquidFun, lifetimes advance while paused, but particles do not move
	particleDef.position = (b2Vec2){ 0.0f, 1.0f };
	particleDef.velocity = (b2Vec2){ 1.0f, 0.0f };
	particleDef.lifetime = 0.5f;
	particleDef.userData = NULL;
	b2ParticleSystem_CreateParticle( systemId, &particleDef );
	b2ParticleSystem_SetPaused( systemId, true );
	Step( worldId, 25 );
	ENSURE( b2ParticleSystem_GetParticleCount( systemId ) == 11 );
	ENSURE( b2ParticleSystem_GetPositions( systemId )[10].x == 0.0f );
	Step( worldId, 10 );
	ENSURE( b2ParticleSystem_GetParticleCount( systemId ) == 10 );
	b2ParticleSystem_SetPaused( systemId, false );
	b2DestroyWorld( worldId );

	// Destruction by age at the maximum count
	worldId = b2CreateWorld( &worldDef );
	b2ParticleSystemDef systemDef = b2DefaultParticleSystemDef();
	systemDef.radius = 0.05f;
	systemDef.maxCount = 100;
	systemDef.destroyByAge = true;
	systemId = b2CreateParticleSystem( worldId, &systemDef );

	FeatureRandom random = { 11 };
	int created = 0;
	for ( int batch = 0; batch < 10; ++batch )
	{
		for ( int i = 0; i < 10; ++i )
		{
			particleDef = b2DefaultParticleDef();
			particleDef.position =
				(b2Vec2){ FeatureRandomFloat( &random, -2.0f, 2.0f ), FeatureRandomFloat( &random, -2.0f, 2.0f ) };
			particleDef.userData = (void*)(intptr_t)( ++created );
			ENSURE( b2ParticleSystem_CreateParticle( systemId, &particleDef ) != B2_NULL_INDEX );
		}
		Step( worldId, 1 );
	}

	ENSURE( b2ParticleSystem_GetParticleCount( systemId ) == 100 );

	// A finite lifetime particle is preferred, then the oldest
	particleDef.lifetime = 10.0f;
	particleDef.userData = (void*)(intptr_t)( ++created );
	b2ParticleSystem_CreateParticle( systemId, &particleDef );
	particleDef.lifetime = 0.0f;
	for ( int i = 0; i < 15; ++i )
	{
		particleDef.userData = (void*)(intptr_t)( ++created );
		ENSURE( b2ParticleSystem_CreateParticle( systemId, &particleDef ) != B2_NULL_INDEX );
	}

	ENSURE( b2ParticleSystem_GetParticleCount( systemId ) == 100 );
	int count = b2ParticleSystem_GetParticleCount( systemId );
	userData = b2ParticleSystem_GetParticleUserData( systemId );
	int remaining[12] = { 0 };
	for ( int i = 0; i < count; ++i )
	{
		int id = (int)(intptr_t)userData[i];
		remaining[( id - 1 ) / 10] += 1;
	}

	// 16 created: the finite particle 101 and 15 of the oldest. Ages are quantized by the lifetime
	// granularity, so the first batch goes first, then 5 of the second batch.
	printf( "  remaining per batch %d %d %d, new %d %d\n", remaining[0], remaining[1], remaining[2], remaining[10],
			remaining[11] );
	ENSURE( remaining[0] == 0 );
	ENSURE( remaining[1] == 5 );
	for ( int b = 2; b < 10; ++b )
	{
		ENSURE( remaining[b] == 10 );
	}
	ENSURE( remaining[10] == 9 && remaining[11] == 6 );

	// The expiration order: infinite lifetimes first, oldest first, then by decreasing expiration time
	const int* order = b2ParticleSystem_GetIndicesByExpirationTime( systemId );
	const int* expirationTimes = b2ParticleSystem_GetExpirationTimes( systemId );
	for ( int i = 1; i < count; ++i )
	{
		int e0 = expirationTimes[order[i - 1]];
		int e1 = expirationTimes[order[i]];
		ENSURE( ( e0 <= 0 && e1 > 0 ) || ( ( e0 <= 0 ) == ( e1 <= 0 ) && e0 >= e1 ) );
	}

	// Without destruction by age the system is full
	b2ParticleSystem_SetDestructionByAge( systemId, false );
	ENSURE( b2ParticleSystem_CreateParticle( systemId, &particleDef ) == B2_NULL_INDEX );

	Step( worldId, 1 );
	ENSURE( b2ParticleSystem_GetParticleCount( systemId ) == 100 );
	b2DestroyWorld( worldId );
	return 0;
}

// Join moves particles and connects the groups, split separates connected components
static int ParticleJoinSplitTest( void )
{
	b2WorldDef worldDef = b2DefaultWorldDef();
	worldDef.gravity = b2Vec2_zero;
	b2WorldId worldId = b2CreateWorld( &worldDef );
	b2ParticleSystemId systemId = MakeSystem( worldId, 0.05f );

	b2ParticleGroupId groupA = MakeBlock( systemId, (b2Vec2){ -0.3f, 0.0f }, 0.3f, 0.3f, b2_springParticle, 0 );
	int pairsA = b2ParticleSystem_GetPairCount( systemId );
	b2ParticleGroupId groupB =
		MakeBlock( systemId, (b2Vec2){ 0.3f + 0.075f, 0.0f }, 0.3f, 0.3f, b2_springParticle, b2_solidParticleGroup );
	int pairsAB = b2ParticleSystem_GetPairCount( systemId );
	int countA = b2ParticleGroup_GetParticleCount( groupA );
	int countB = b2ParticleGroup_GetParticleCount( groupB );
	ENSURE( pairsA > 0 && pairsAB > pairsA );
	ENSURE( b2ParticleSystem_GetParticleGroupCount( systemId ) == 2 );

	b2JoinParticleGroups( groupA, groupB );
	ENSURE( b2ParticleGroup_IsValid( groupB ) == false );
	ENSURE( b2ParticleGroup_GetParticleCount( groupA ) == countA + countB );
	ENSURE( b2ParticleGroup_GetFlags( groupA ) == b2_solidParticleGroup );
	ENSURE( b2ParticleSystem_GetParticleGroupCount( systemId ) == 1 );
	int pairsJoined = b2ParticleSystem_GetPairCount( systemId );
	printf( "  pairs A %d A+B %d joined %d\n", pairsA, pairsAB, pairsJoined );
	ENSURE( pairsJoined > pairsAB );

	// Joining through the group definition
	b2ParticleGroupDef groupDef = b2DefaultParticleGroupDef();
	b2Polygon box = b2MakeBox( 0.1f, 0.1f );
	groupDef.shape = b2MakeProxy( box.vertices, box.count, 0.0f );
	groupDef.position = (b2Vec2){ 0.0f, 0.4f };
	groupDef.flags = b2_springParticle;
	groupDef.groupId = groupA;
	b2ParticleGroupId joined = b2CreateParticleGroup( systemId, &groupDef );
	ENSURE( B2_ID_EQUALS( joined, groupA ) );
	ENSURE( b2ParticleSystem_GetParticleGroupCount( systemId ) == 1 );
	ENSURE( b2ParticleSystem_GetPairCount( systemId ) > pairsJoined );
	b2DestroyWorld( worldId );

	// Split: one group made of three separate clusters
	worldId = b2CreateWorld( &worldDef );
	systemId = MakeSystem( worldId, 0.05f );
	b2Vec2 points[64];
	int count = 0;
	for ( int i = 0; i < 30; ++i )
	{
		points[count++] = (b2Vec2){ -2.0f + 0.07f * ( i % 6 ), 0.07f * ( i / 6 ) };
	}
	for ( int i = 0; i < 20; ++i )
	{
		points[count++] = (b2Vec2){ 0.07f * ( i % 5 ), 0.07f * ( i / 5 ) };
	}
	for ( int i = 0; i < 10; ++i )
	{
		points[count++] = (b2Vec2){ 2.0f + 0.07f * ( i % 5 ), 0.07f * ( i / 5 ) };
	}

	groupDef = b2DefaultParticleGroupDef();
	groupDef.positions = points;
	groupDef.positionCount = count;
	groupDef.groupFlags = b2_solidParticleGroup;
	int userData = 7;
	groupDef.userData = &userData;
	b2ParticleGroupId groupId = b2CreateParticleGroup( systemId, &groupDef );
	ENSURE( b2ParticleGroup_GetParticleCount( groupId ) == 60 );

	b2SplitParticleGroup( groupId );
	ENSURE( b2ParticleSystem_GetParticleGroupCount( systemId ) == 3 );
	ENSURE( b2ParticleGroup_GetParticleCount( groupId ) == 30 );

	b2ParticleGroupId groups[3];
	ENSURE( b2ParticleSystem_GetParticleGroups( systemId, groups, 3 ) == 3 );
	int counts[3];
	for ( int i = 0; i < 3; ++i )
	{
		counts[i] = b2ParticleGroup_GetParticleCount( groups[i] );
		ENSURE( b2ParticleGroup_GetUserData( groups[i] ) == &userData );
		ENSURE( b2ParticleGroup_GetFlags( groups[i] ) == b2_solidParticleGroup );
		GroupBox gb = MeasureGroup( systemId, groups[i] );
		ENSURE( gb.box.upperBound.x - gb.box.lowerBound.x < 0.5f );
	}
	ENSURE( counts[0] + counts[1] + counts[2] == 60 );
	Step( worldId, 2 );
	ENSURE( AllFinite( systemId ) );
	b2DestroyWorld( worldId );
	return 0;
}

// Handles follow their particles through sorts and die with them
static int ParticleHandleTest( void )
{
	b2WorldDef worldDef = b2DefaultWorldDef();
	b2WorldId worldId = b2CreateWorld( &worldDef );
	MakeContainer( worldId, 2.0f, 4.0f );
	b2ParticleSystemId systemId = MakeSystem( worldId, 0.05f );

	FeatureRandom random = { 5 };
	int count = 500;
	for ( int i = 0; i < count; ++i )
	{
		b2ParticleDef particleDef = b2DefaultParticleDef();
		particleDef.position =
			(b2Vec2){ FeatureRandomFloat( &random, -1.9f, 1.9f ), FeatureRandomFloat( &random, 0.1f, 3.9f ) };
		particleDef.userData = (void*)(intptr_t)( i + 1 );
		b2ParticleSystem_CreateParticle( systemId, &particleDef );
	}

	int* handles = malloc( count * sizeof( int ) );
	for ( int i = 0; i < count; ++i )
	{
		handles[i] = b2ParticleSystem_GetParticleHandle( systemId, i );
		ENSURE( handles[i] == b2ParticleSystem_GetParticleHandle( systemId, i ) );
	}

	Step( worldId, 30 );

	void** userData = b2ParticleSystem_GetParticleUserData( systemId );
	int moved = 0;
	for ( int i = 0; i < count; ++i )
	{
		int index = b2ParticleSystem_GetParticleIndex( systemId, handles[i] );
		ENSURE( index != B2_NULL_INDEX );
		ENSURE( (intptr_t)userData[index] == i + 1 );
		moved += index != i;
	}
	ENSURE( moved > count / 2 );

	// Destroy every third particle
	for ( int i = 0; i < count; i += 3 )
	{
		b2ParticleSystem_DestroyParticle( systemId, b2ParticleSystem_GetParticleIndex( systemId, handles[i] ) );
	}

	Step( worldId, 10 );
	userData = b2ParticleSystem_GetParticleUserData( systemId );
	for ( int i = 0; i < count; ++i )
	{
		int index = b2ParticleSystem_GetParticleIndex( systemId, handles[i] );
		if ( i % 3 == 0 )
		{
			ENSURE( index == B2_NULL_INDEX );
		}
		else
		{
			ENSURE( index != B2_NULL_INDEX && (intptr_t)userData[index] == i + 1 );
		}
	}

	// Released handles are reused
	b2ParticleSystem_ReleaseParticleHandle( systemId, handles[0] );
	b2ParticleSystem_ReleaseParticleHandle( systemId, handles[1] );
	ENSURE( b2ParticleSystem_GetParticleIndex( systemId, handles[1] ) == B2_NULL_INDEX );
	int index2 = b2ParticleSystem_GetParticleIndex( systemId, handles[2] );
	b2ParticleSystem_ReleaseParticleHandle( systemId, handles[2] );
	int handle = b2ParticleSystem_GetParticleHandle( systemId, index2 );
	ENSURE( handle == handles[2] || handle == handles[1] || handle == handles[0] );
	ENSURE( b2ParticleSystem_GetParticleIndex( systemId, handle ) == index2 );

	free( handles );
	b2DestroyWorld( worldId );
	return 0;
}

typedef struct QueryResult
{
	int count;
	char* hits;
} QueryResult;

static bool QueryCollect( int index, void* context )
{
	QueryResult* result = context;
	result->hits[index] += 1;
	result->count += 1;
	return true;
}

typedef struct RayResult
{
	int index;
	float fraction;
	b2Vec2 point;
	b2Vec2 normal;
} RayResult;

static float RayClosest( int index, b2Vec2 point, b2Vec2 normal, float fraction, void* context )
{
	RayResult* result = context;
	result->index = index;
	result->fraction = fraction;
	result->point = point;
	result->normal = normal;
	return fraction;
}

// Queries and ray casts agree with brute force
static int ParticleQueryTest( void )
{
	b2WorldDef worldDef = b2DefaultWorldDef();
	b2WorldId worldId = b2CreateWorld( &worldDef );
	MakeContainer( worldId, 3.0f, 4.0f );
	b2ParticleSystemId systemId = MakeSystem( worldId, 0.03f );
	MakeBlock( systemId, (b2Vec2){ -1.0f, 1.5f }, 1.5f, 1.2f, b2_waterParticle, 0 );
	Step( worldId, 20 );

	FeatureRandom random = { 21 };
	for ( int round = 0; round < 2; ++round )
	{
		if ( round == 1 )
		{
			// Move particles without a step: the query index must be rebuilt
			int n = b2ParticleSystem_GetParticleCount( systemId );
			b2Vec2* positions = b2ParticleSystem_GetMutablePositions( systemId );
			for ( int i = 0; i < n; i += 2 )
			{
				positions[i].x += 0.5f;
			}
		}

		int count = b2ParticleSystem_GetParticleCount( systemId );
		const b2Vec2* p = b2ParticleSystem_GetPositions( systemId );
		QueryResult result = { 0, calloc( count, 1 ) };

		for ( int test = 0; test < 20; ++test )
		{
			b2Vec2 c = { FeatureRandomFloat( &random, -2.5f, 1.0f ), FeatureRandomFloat( &random, 0.0f, 3.0f ) };
			b2Vec2 h = { FeatureRandomFloat( &random, 0.01f, 1.0f ), FeatureRandomFloat( &random, 0.01f, 1.0f ) };
			b2AABB box = { b2Sub( c, h ), b2Add( c, h ) };

			memset( result.hits, 0, count );
			result.count = 0;
			b2ParticleSystem_OverlapAABB( systemId, box, QueryCollect, &result );
			int expected = 0;
			for ( int i = 0; i < count; ++i )
			{
				bool inside = box.lowerBound.x < p[i].x && p[i].x < box.upperBound.x && box.lowerBound.y < p[i].y &&
							  p[i].y < box.upperBound.y;
				ENSURE( result.hits[i] == ( inside ? 1 : 0 ) );
				expected += inside;
			}
			ENSURE( result.count == expected );

			// Circle, capsule and rotated polygon
			b2Vec2 zero = b2Vec2_zero;
			b2Vec2 segment[2] = { { -0.3f, 0.0f }, { 0.3f, 0.1f } };
			b2Polygon hexagon = b2MakeOffsetBox( 0.4f, 0.2f, (b2Vec2){ 0.1f, 0.0f }, b2MakeRot( 0.3f ) );
			b2ShapeProxy proxies[3] = { b2MakeProxy( &zero, 1, h.x ), b2MakeProxy( segment, 2, 0.1f ),
										b2MakeProxy( hexagon.vertices, hexagon.count, 0.0f ) };
			b2Transform xf = { c, b2MakeRot( 0.7f * test ) };
			for ( int k = 0; k < 3; ++k )
			{
				memset( result.hits, 0, count );
				result.count = 0;
				b2ParticleSystem_OverlapShape( systemId, proxies + k, xf, QueryCollect, &result );
				expected = 0;
				for ( int i = 0; i < count; ++i )
				{
					b2Vec2 local = b2InvTransformPoint( xf, p[i] );
					bool inside;
					if ( k == 0 )
					{
						inside = b2LengthSquared( local ) <= h.x * h.x;
					}
					else if ( k == 1 )
					{
						b2Capsule capsule = { segment[0], segment[1], 0.1f };
						inside = b2PointInCapsule( &capsule, local );
					}
					else
					{
						inside = b2PointInPolygon( &hexagon, local );
					}
					ENSURE( result.hits[i] == ( inside ? 1 : 0 ) );
					expected += inside;
				}
				ENSURE( result.count == expected );
			}

			// Ray cast: closest hit as LiquidFun, discs of one diameter
			b2Vec2 origin = { FeatureRandomFloat( &random, -3.0f, 1.0f ), FeatureRandomFloat( &random, -0.5f, 4.0f ) };
			b2Vec2 translation = { FeatureRandomFloat( &random, -3.0f, 3.0f ),
								   FeatureRandomFloat( &random, -3.0f, 3.0f ) };
			RayResult ray = { B2_NULL_INDEX, 1.0f, { 0 }, { 0 } };
			b2ParticleSystem_CastRay( systemId, origin, translation, RayClosest, &ray );

			float diameter = 0.06f;
			float bestT = FLT_MAX;
			int bestIndex = B2_NULL_INDEX;
			float v2 = b2Dot( translation, translation );
			for ( int i = 0; i < count; ++i )
			{
				b2Vec2 rp = b2Sub( origin, p[i] );
				float pv = b2Dot( rp, translation );
				float p2 = b2Dot( rp, rp );
				float determinant = pv * pv - v2 * ( p2 - diameter * diameter );
				if ( determinant < 0.0f )
				{
					continue;
				}
				float sq = sqrtf( determinant );
				float t = ( -pv - sq ) / v2;
				if ( t < 0.0f )
				{
					t = ( -pv + sq ) / v2;
				}
				if ( 0.0f <= t && t <= 1.0f && t < bestT )
				{
					bestT = t;
					bestIndex = i;
				}
			}

			if ( bestIndex == B2_NULL_INDEX )
			{
				ENSURE( ray.index == B2_NULL_INDEX );
			}
			else
			{
				ENSURE( ray.index != B2_NULL_INDEX );
				ENSURE_SMALL( ray.fraction - bestT, 1e-5f );
				ENSURE_SMALL( b2Length( ray.normal ) - 1.0f, 1e-4f );
			}
		}

		// Destroy in shape
		b2Vec2 zero = b2Vec2_zero;
		b2ShapeProxy circle = b2MakeProxy( &zero, 1, 0.3f );
		b2Transform xf = { { -1.0f, 0.3f }, b2Rot_identity };
		int expected = 0;
		for ( int i = 0; i < count; ++i )
		{
			expected += b2DistanceSquared( p[i], xf.p ) <= 0.09f;
		}
		int destroyed = b2ParticleSystem_DestroyParticlesInShape( systemId, &circle, xf );
		ENSURE( destroyed == expected );
		ENSURE( b2ParticleSystem_GetParticleCount( systemId ) == count );
		Step( worldId, 1 );
		ENSURE( b2ParticleSystem_GetParticleCount( systemId ) == count - destroyed );
		printf( "  round %d destroyed %d\n", round, destroyed );

		free( result.hits );
	}

	ENSURE( b2ParticleSystem_ComputeCollisionEnergy( systemId ) >= 0.0f );
	b2DestroyWorld( worldId );
	return 0;
}

// Strict contact checks remove contacts that point the wrong way at the seam of two boxes
static int RunSeam( bool strict )
{
	b2WorldDef worldDef = b2DefaultWorldDef();
	b2WorldId worldId = b2CreateWorld( &worldDef );
	b2BodyDef bodyDef = b2DefaultBodyDef();
	b2BodyId groundId = b2CreateBody( worldId, &bodyDef );
	b2ShapeDef shapeDef = b2DefaultShapeDef();
	b2Polygon left = b2MakeOffsetBox( 1.0f, 0.5f, (b2Vec2){ -1.0f, -0.5f }, b2Rot_identity );
	b2Polygon right = b2MakeOffsetBox( 1.0f, 0.5f, (b2Vec2){ 1.0f, -0.5f }, b2Rot_identity );
	b2CreatePolygonShape( groundId, &shapeDef, &left );
	b2CreatePolygonShape( groundId, &shapeDef, &right );

	b2ParticleSystemDef systemDef = b2DefaultParticleSystemDef();
	systemDef.radius = 0.05f;
	systemDef.strictContactCheck = strict;
	b2ParticleSystemId systemId = b2CreateParticleSystem( worldId, &systemDef );
	ENSURE( b2ParticleSystem_GetStrictContactCheck( systemId ) == strict );
	b2Vec2 points[11];
	for ( int i = 0; i < 11; ++i )
	{
		points[i] = (b2Vec2){ -0.3f + 0.06f * i, 0.045f };
	}
	b2ParticleGroupDef groupDef = b2DefaultParticleGroupDef();
	groupDef.positions = points;
	groupDef.positionCount = 11;
	b2CreateParticleGroup( systemId, &groupDef );

	Step( worldId, 1 );
	int count = b2ParticleSystem_GetBodyContactCount( systemId );
	const b2ParticleBodyContact* contacts = b2ParticleSystem_GetBodyContacts( systemId );
	int sideways = 0;
	for ( int i = 0; i < count; ++i )
	{
		sideways += fabsf( contacts[i].normal.x ) > 0.5f;
	}

	printf( "  strict %d body contacts %d sideways %d\n", strict, count, sideways );
	b2DestroyWorld( worldId );
	return sideways;
}

static int ParticleStrictContactTest( void )
{
	ENSURE( RunSeam( false ) > 0 );
	ENSURE( RunSeam( true ) == 0 );
	return 0;
}

// Reading buffers does not invalidate the group aggregates, mutable access does
static int ParticleAccessTest( void )
{
	b2WorldDef worldDef = b2DefaultWorldDef();
	b2WorldId worldId = b2CreateWorld( &worldDef );
	b2ParticleSystemId systemId = MakeSystem( worldId, 0.05f );
	b2ParticleGroupId groupId = MakeBlock( systemId, (b2Vec2){ 0.0f, 0.0f }, 0.3f, 0.3f, b2_waterParticle, 0 );

	b2Vec2 center0 = b2ParticleGroup_GetCenter( groupId );
	b2ParticleSystem* system = b2GetParticleSystemFromId( systemId );
	int stamp = system->stamp;
	b2ParticleSystem_GetPositions( systemId );
	b2ParticleSystem_GetVelocities( systemId );
	ENSURE( system->stamp == stamp );

	b2Vec2* p = b2ParticleSystem_GetMutablePositions( systemId );
	int count = b2ParticleSystem_GetParticleCount( systemId );
	for ( int i = 0; i < count; ++i )
	{
		p[i].x += 1.0f;
	}
	ENSURE_SMALL( b2ParticleGroup_GetCenter( groupId ).x - center0.x - 1.0f, 1e-4f );

	b2ParticleSystem_SetParticlePosition( systemId, 0, (b2Vec2){ 5.0f, 5.0f } );
	ENSURE( b2ParticleSystem_GetParticlePosition( systemId, 0 ).x == 5.0f );
	b2ParticleSystem_SetParticleVelocity( systemId, 0, (b2Vec2){ 1.0f, 2.0f } );
	ENSURE( b2ParticleSystem_GetParticleVelocity( systemId, 0 ).y == 2.0f );

	// A segment is stroked as a LiquidFun edge shape
	b2Vec2 segment[2] = { { 0.0f, 2.0f }, { 1.0f, 2.0f } };
	b2ParticleGroupDef strokeDef = b2DefaultParticleGroupDef();
	strokeDef.shape = b2MakeProxy( segment, 2, 0.0f );
	b2ParticleGroupId strokeId = b2CreateParticleGroup( systemId, &strokeDef );
	ENSURE( b2ParticleGroup_GetParticleCount( strokeId ) == 14 );

	ENSURE( b2CalculateParticleIterations( 10.0f, 0.05f, 1.0f / 60.0f ) == 3 );

	// Tuning values
	b2ParticleSystem_SetViscousStrength( systemId, 0.75f );
	ENSURE( b2ParticleSystem_GetViscousStrength( systemId ) == 0.75f );
	b2ParticleSystem_SetStaticPressureIterations( systemId, 3 );
	ENSURE( b2ParticleSystem_GetStaticPressureIterations( systemId ) == 3 );
	ENSURE( b2ParticleSystem_GetDestructionByAge( systemId ) );

	b2DestroyWorld( worldId );
	return 0;
}

static void HashParticleSystem( uint32_t* hash, b2ParticleSystemId systemId )
{
	int count = b2ParticleSystem_GetParticleCount( systemId );
	*hash = b2Hash( *hash, (const uint8_t*)b2ParticleSystem_GetPositions( systemId ), count * (int)sizeof( b2Vec2 ) );
	*hash = b2Hash( *hash, (const uint8_t*)b2ParticleSystem_GetVelocities( systemId ), count * (int)sizeof( b2Vec2 ) );
	*hash =
		b2Hash( *hash, (const uint8_t*)b2ParticleSystem_GetColors( systemId ), count * (int)sizeof( b2ParticleColor ) );
	*hash = b2Hash( *hash, (const uint8_t*)b2ParticleSystem_GetFlags( systemId ), count * (int)sizeof( uint32_t ) );
	*hash = b2Hash( *hash, (const uint8_t*)b2ParticleSystem_GetPairs( systemId ),
					b2ParticleSystem_GetPairCount( systemId ) * (int)sizeof( b2ParticlePair ) );
	*hash = b2Hash( *hash, (const uint8_t*)b2ParticleSystem_GetTriads( systemId ),
					b2ParticleSystem_GetTriadCount( systemId ) * (int)sizeof( b2ParticleTriad ) );
	*hash = b2Hash( *hash, (const uint8_t*)b2ParticleSystem_GetContacts( systemId ),
					b2ParticleSystem_GetContactCount( systemId ) * (int)sizeof( b2ParticleContact ) );
}

// How the all features scene is stepped
typedef enum FeatureStepMode
{
	FeatureStepScheduler,
	FeatureStepReversePull,
	FeatureStepForwardPull,
} FeatureStepMode;

// Pull model step that runs the tasks of each batch on this thread, in reverse or forward order
static void StepPull( b2WorldId worldId, bool reverse )
{
	b2TaskBatch batch = b2World_BeginStep( worldId, 1.0f / 60.0f, 4 );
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

// Task statistics of the particle phase over all steps of a scene
typedef struct FeatureStepStats
{
	int maxStepTaskCount;
	int maxEnqueueCount;
	int maxSlotCount;
	int slotCapacity;
	int inlineSlotCount;
} FeatureStepStats;

// A scene with every feature: water, elastic, spring, rigid, solid, viscous, powder, tensile, color
// mixing, static pressure, barrier, reactive and repulsive particles, lifetimes with destruction by
// age at the maximum count, and dynamic bodies.
static uint32_t RunAllFeatures( int workerCount, int iterationCount, FeatureStepMode mode, int* stripCount, int* particleCount,
								FeatureStepStats* stats )
{
	b2WorldDef worldDef = b2DefaultWorldDef();
	worldDef.workerCount = workerCount;
	b2WorldId worldId = b2CreateWorld( &worldDef );
	b2BodyId groundId = MakeContainer( worldId, 4.0f, 4.0f );
	b2ShapeDef shapeDef = b2DefaultShapeDef();
	b2Polygon ramp = b2MakeOffsetBox( 1.0f, 0.05f, (b2Vec2){ 2.5f, 2.0f }, b2MakeRot( 0.3f ) );
	b2CreatePolygonShape( groundId, &shapeDef, &ramp );

	b2ParticleSystemDef systemDef = b2DefaultParticleSystemDef();
	systemDef.radius = 0.03f;
	systemDef.iterationCount = iterationCount;
	systemDef.maxCount = 9000;
	systemDef.strictContactCheck = true;
	systemDef.staticPressureIterations = 10;
	b2ParticleSystemId systemId = b2CreateParticleSystem( worldId, &systemDef );

	b2ParticleColor blue = { 40, 120, 255, 255 };
	MakeBlock( systemId, (b2Vec2){ -2.0f, 0.6f }, 1.95f, 0.55f, b2_waterParticle | b2_colorMixingParticle, 0 );
	b2ParticleGroupDef groupDef = b2DefaultParticleGroupDef();
	b2Polygon box = b2MakeBox( 0.3f, 0.3f );
	groupDef.shape = b2MakeProxy( box.vertices, box.count, 0.0f );
	groupDef.color = blue;

	uint32_t kinds[][2] = {
		{ b2_elasticParticle, 0 },
		{ b2_springParticle, 0 },
		{ b2_waterParticle, b2_rigidParticleGroup | b2_solidParticleGroup },
		{ b2_viscousParticle | b2_colorMixingParticle, 0 },
		{ b2_powderParticle, 0 },
		{ b2_tensileParticle, b2_solidParticleGroup },
		{ b2_staticPressureParticle, 0 },
		{ b2_repulsiveParticle, 0 },
		{ b2_springParticle | b2_reactiveParticle, 0 },
		{ b2_elasticParticle, b2_rigidParticleGroup },
	};

	for ( int i = 0; i < ARRAY_COUNT( kinds ); ++i )
	{
		groupDef.position = (b2Vec2){ -3.4f + 0.75f * i, 2.0f + 0.4f * ( i % 3 ) };
		groupDef.flags = kinds[i][0];
		groupDef.groupFlags = kinds[i][1];
		groupDef.color = (b2ParticleColor){ (uint8_t)( 25 * i ), (uint8_t)( 255 - 20 * i ), 128, 255 };
		groupDef.lifetime = i == 4 ? 3.0f : 0.0f;
		b2CreateParticleGroup( systemId, &groupDef );
	}

	// A barrier wall
	b2Vec2 points[40];
	for ( int i = 0; i < 40; ++i )
	{
		points[i] = (b2Vec2){ 1.0f, 0.02f + 0.03f * i };
	}
	groupDef = b2DefaultParticleGroupDef();
	groupDef.positions = points;
	groupDef.positionCount = 40;
	groupDef.flags = b2_barrierParticle | b2_wallParticle;
	b2CreateParticleGroup( systemId, &groupDef );

	b2BodyDef bodyDef = b2DefaultBodyDef();
	bodyDef.type = b2_dynamicBody;
	shapeDef.density = 0.5f;
	b2BodyId bodyIds[2];
	bodyDef.position = (b2Pos){ 2.5f, 3.0f };
	bodyIds[0] = b2CreateBody( worldId, &bodyDef );
	b2Polygon bodyBox = b2MakeBox( 0.3f, 0.2f );
	b2CreatePolygonShape( bodyIds[0], &shapeDef, &bodyBox );
	bodyDef.position = (b2Pos){ -1.0f, 3.0f };
	bodyIds[1] = b2CreateBody( worldId, &bodyDef );
	b2Circle circle = { { 0.0f, 0.0f }, 0.25f };
	b2CreateCircleShape( bodyIds[1], &shapeDef, &circle );

	FeatureRandom random = { 77 };
	for ( int step = 0; step < 150; ++step )
	{
		// An emitter with lifetimes at the maximum count
		for ( int i = 0; i < 20; ++i )
		{
			b2ParticleDef particleDef = b2DefaultParticleDef();
			particleDef.position = (b2Vec2){ 3.0f + FeatureRandomFloat( &random, -0.5f, 0.5f ), 3.8f };
			particleDef.velocity = (b2Vec2){ -1.0f, 0.0f };
			particleDef.lifetime = FeatureRandomFloat( &random, 0.5f, 2.0f );
			particleDef.flags = ( i % 4 ) == 0 ? b2_springParticle | b2_reactiveParticle : b2_waterParticle;
			b2ParticleSystem_CreateParticle( systemId, &particleDef );
		}

		if ( step == 60 )
		{
			b2ParticleGroupId groups[32];
			int groupCount = b2ParticleSystem_GetParticleGroups( systemId, groups, 32 );
			b2JoinParticleGroups( groups[1], groups[2] );
			b2SplitParticleGroup( groups[0] );
			b2Vec2 zero = b2Vec2_zero;
			b2ShapeProxy hole = b2MakeProxy( &zero, 1, 0.2f );
			b2ParticleSystem_DestroyParticlesInShape( systemId, &hole,
													  (b2Transform){ { -3.0f, 0.5f }, b2Rot_identity } );
			B2_UNUSED( groupCount );
		}

		if ( mode == FeatureStepScheduler )
		{
			b2World_Step( worldId, 1.0f / 60.0f, 4 );
		}
		else
		{
			StepPull( worldId, mode == FeatureStepReversePull );
		}

		const b2ParticleStepContext* stepContext = &b2GetWorldFromId( worldId )->particleStepContext;
		b2Counters counters = b2World_GetCounters( worldId );
		stats->maxStepTaskCount = b2MaxInt( stats->maxStepTaskCount, stepContext->stepTaskCount );
		stats->maxEnqueueCount = b2MaxInt( stats->maxEnqueueCount, counters.enqueueCount );
		stats->maxSlotCount = b2MaxInt( stats->maxSlotCount, stepContext->stepMaxSlotCount );
		stats->slotCapacity = stepContext->slotCapacity;
		stats->inlineSlotCount += stepContext->stepInlineSlotCount;
	}

	*stripCount = b2GetParticleSystemFromId( systemId )->strips.count;
	*particleCount = b2ParticleSystem_GetParticleCount( systemId );

	uint32_t hash = B2_HASH_INIT;
	HashParticleSystem( &hash, systemId );
	for ( int i = 0; i < 2; ++i )
	{
		b2WorldTransform xf = b2Body_GetTransform( bodyIds[i] );
		hash = b2Hash( hash, (const uint8_t*)&xf, sizeof( xf ) );
	}

	b2DestroyWorld( worldId );
	return hash;
}

// Expected hashes of the all features scene for 1 and 2 iterations. They depend on the strip partition,
// so they are only checked for the default target. Rigid groups rotate with cosf and sinf (as
// LiquidFun), so this scene also depends on the C library.
#if B2_PARTICLE_STRIP_TARGET == 256
#if defined( BOX2D_DOUBLE_PRECISION )
static const uint32_t AllFeaturesExpectedHashes[2] = { 0xEE616BB5, 0x3736C10E };
#else
static const uint32_t AllFeaturesExpectedHashes[2] = { 0xE1A1AA16, 0x1E88F7C2 };
#endif
#define ALL_FEATURES_EXPECTED_HASHES
#endif

static int ParticleAllFeaturesDeterminismTest( void )
{
	for ( int iterationCount = 1; iterationCount <= 2; ++iterationCount )
	{
		int stripCount = 0, particleCount = 0;
		FeatureStepStats stats = { 0 };
		uint32_t reference = RunAllFeatures( 1, iterationCount, FeatureStepScheduler, &stripCount, &particleCount, &stats );
		printf( "  iterations=%d particles=%d strips=%d workers=1 hash=0x%08X\n", iterationCount, particleCount,
				stripCount, reference );
		ENSURE( stripCount >= 4 );
#if defined( ALL_FEATURES_EXPECTED_HASHES )
		ENSURE( reference == AllFeaturesExpectedHashes[iterationCount - 1] );
#endif

		int workerCounts[] = { 2, 4, 8 };
		for ( int i = 0; i < ARRAY_COUNT( workerCounts ); ++i )
		{
			int workerCount = workerCounts[i];
			stats = (FeatureStepStats){ 0 };
			uint32_t hash = RunAllFeatures( workerCount, iterationCount, FeatureStepScheduler, &stripCount, &particleCount,
											&stats );
			printf( "  iterations=%d workers=%d hash=0x%08X tasks %d enqueues %d slots %d of %d inline %d\n", iterationCount,
					workerCount, hash, stats.maxStepTaskCount, stats.maxEnqueueCount, stats.maxSlotCount,
					stats.slotCapacity, stats.inlineSlotCount );
			ENSURE( hash == reference );

			// One batch of at most workerCount tasks per step, and no slot fell back to inline execution
			ENSURE( stats.maxStepTaskCount <= workerCount );
			ENSURE( stats.maxEnqueueCount < 64 );
			ENSURE( stats.inlineSlotCount == 0 );
			ENSURE( stats.maxSlotCount <= stats.slotCapacity );
		}

		stats = (FeatureStepStats){ 0 };
		uint32_t hash = RunAllFeatures( 4, iterationCount, FeatureStepReversePull, &stripCount, &particleCount, &stats );
		printf( "  iterations=%d reverse pull hash=0x%08X\n", iterationCount, hash );
		ENSURE( hash == reference );
		ENSURE( stats.inlineSlotCount == 0 );

		stats = (FeatureStepStats){ 0 };
		hash = RunAllFeatures( 8, iterationCount, FeatureStepForwardPull, &stripCount, &particleCount, &stats );
		printf( "  iterations=%d forward pull hash=0x%08X\n", iterationCount, hash );
		ENSURE( hash == reference );
		ENSURE( stats.inlineSlotCount == 0 );
	}
	return 0;
}


// b2ParticleGroup_ComputeRotation: the best fit rotation of elastic groups follows their spin, rigid groups
// return their transform rotation and groups without triads have no rotation.
static int ParticleGroupRotationTest( void )
{
	b2WorldDef worldDef = b2DefaultWorldDef();
	worldDef.gravity = b2Vec2_zero;
	b2WorldId worldId = b2CreateWorld( &worldDef );
	b2ParticleSystemId systemId = MakeSystem( worldId, 0.05f );

	float angle0 = 0.4f;
	float angularVelocity = 1.5f;
	b2Polygon box = b2MakeBox( 0.6f, 0.3f );
	b2ParticleGroupDef groupDef = b2DefaultParticleGroupDef();
	groupDef.shape = b2MakeProxy( box.vertices, box.count, 0.0f );
	groupDef.position = (b2Vec2){ -2.0f, 0.0f };
	groupDef.rotation = b2MakeRot( angle0 );
	groupDef.angularVelocity = angularVelocity;
	groupDef.flags = b2_elasticParticle;
	b2ParticleGroupId elasticId = b2CreateParticleGroup( systemId, &groupDef );

	groupDef.position = (b2Vec2){ 2.0f, 0.0f };
	groupDef.flags = b2_waterParticle;
	groupDef.groupFlags = b2_rigidParticleGroup;
	b2ParticleGroupId rigidId = b2CreateParticleGroup( systemId, &groupDef );

	b2ParticleGroupId waterId = MakeBlock( systemId, (b2Vec2){ 0.0f, 3.0f }, 0.3f, 0.3f, b2_waterParticle, 0 );

	// At creation the rest shapes fit exactly: the creation rotation
	b2Rot q = b2Rot_identity;
	ENSURE( b2ParticleGroup_ComputeRotation( elasticId, &q ) );
	ENSURE_SMALL( q.c - groupDef.rotation.c, 1.0e-6f );
	ENSURE_SMALL( q.s - groupDef.rotation.s, 1.0e-6f );

	b2Rot none = { 2.0f, 3.0f };
	ENSURE( b2ParticleGroup_ComputeRotation( waterId, &none ) == false );
	ENSURE( none.c == 2.0f && none.s == 3.0f );

	// The elastic body spins down a little (its deformation dissipates), so compare with its integrated
	// angular velocity
	int stepCount = 30;
	float integrated = b2Rot_GetAngle( q );
	for ( int i = 0; i < stepCount; ++i )
	{
		float w0 = b2ParticleGroup_GetAngularVelocity( elasticId );
		Step( worldId, 1 );
		float w1 = b2ParticleGroup_GetAngularVelocity( elasticId );
		integrated += 0.5f * ( w0 + w1 ) / 60.0f;
	}

	ENSURE( b2ParticleGroup_ComputeRotation( elasticId, &q ) );
	float measured = b2Rot_GetAngle( q );
	float expected = b2Rot_GetAngle( b2MakeRot( angle0 ) ) + angularVelocity * stepCount / 60.0f;
	printf( "  elastic angle %g, integrated %g, rigid %g, free spin %g\n", measured, integrated,
			b2Rot_GetAngle( b2ParticleGroup_GetTransform( rigidId ).q ), expected );
	ENSURE_SMALL( measured - integrated, 0.02f );
	ENSURE( measured > angle0 + 0.5f );

	b2Rot rigidRotation;
	ENSURE( b2ParticleGroup_ComputeRotation( rigidId, &rigidRotation ) );
	b2Rot transformRotation = b2ParticleGroup_GetTransform( rigidId ).q;
	ENSURE( rigidRotation.c == transformRotation.c && rigidRotation.s == transformRotation.s );
	ENSURE_SMALL( b2Rot_GetAngle( rigidRotation ) - expected, 0.05f );

	b2DestroyWorld( worldId );
	return 0;
}

int ParticleFeatureTest( void )
{
	RUN_SUBTEST( ParticleAccessTest );
	RUN_SUBTEST( ParticleElasticTest );
	RUN_SUBTEST( ParticleSpringTest );
	RUN_SUBTEST( ParticleRigidTest );
	RUN_SUBTEST( ParticleRigidOrderTest );
	RUN_SUBTEST( ParticleGroupRotationTest );
	RUN_SUBTEST( ParticleViscousTest );
	RUN_SUBTEST( ParticlePowderRepulsiveTest );
	RUN_SUBTEST( ParticleTensileTest );
	RUN_SUBTEST( ParticleStaticPressureTest );
	RUN_SUBTEST( ParticleColorMixingTest );
	RUN_SUBTEST( ParticleBarrierTest );
	RUN_SUBTEST( ParticleReactiveTest );
	RUN_SUBTEST( ParticleSolidTest );
	RUN_SUBTEST( ParticleLifetimeTest );
	RUN_SUBTEST( ParticleJoinSplitTest );
	RUN_SUBTEST( ParticleHandleTest );
	RUN_SUBTEST( ParticleQueryTest );
	RUN_SUBTEST( ParticleStrictContactTest );
	RUN_SUBTEST( ParticleSceneTest );
	RUN_SUBTEST( ParticleAllFeaturesDeterminismTest );
	return 0;
}
