// SPDX-FileCopyrightText: 2026 Erin Catto
// SPDX-License-Identifier: MIT

#include "particle_scenes.h"

#include "box2d/math_functions.h"
#include "box2d/particle.h"

#include <math.h>

static const char* s_sceneNames[e_particleSceneCount] = {
	"Dam Break",	   "Faucet",	   "Soup",	  "Viscous",	  "Powder",
	"Surface Tension", "Wave Machine", "Barrier", "Color Mixing", "Pointillism",
	"Static Pressure", "Reactive",	   "Gum",
};

const char* GetParticleSceneName( ParticleSceneType type )
{
	return 0 <= type && type < e_particleSceneCount ? s_sceneNames[type] : "";
}

static float SceneRandom( ParticleScene* scene, float lower, float upper )
{
	scene->random = 1664525u * scene->random + 1013904223u;
	float unit = (float)( scene->random >> 8 ) * ( 1.0f / 16777216.0f );
	return lower + ( upper - lower ) * unit;
}

static b2ParticleColor MakeColor( uint8_t r, uint8_t g, uint8_t b )
{
	return (b2ParticleColor){ r, g, b, 255 };
}

// A closed static box with interior [-halfWidth, halfWidth] x [0, height]
static b2BodyId CreateContainer( b2WorldId worldId, float halfWidth, float height )
{
	b2BodyDef bodyDef = b2DefaultBodyDef();
	b2BodyId bodyId = b2CreateBody( worldId, &bodyDef );
	b2ShapeDef shapeDef = b2DefaultShapeDef();

	float t = 0.25f;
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

static b2ParticleSystemId CreateSystem( ParticleScene* scene, float radius )
{
	b2ParticleSystemDef systemDef = b2DefaultParticleSystemDef();
	systemDef.radius = radius;
	scene->systemId = b2CreateParticleSystem( scene->worldId, &systemDef );
	return scene->systemId;
}

static b2ParticleGroupId CreateBox( b2ParticleSystemId systemId, b2Vec2 center, float halfWidth, float halfHeight,
									uint32_t flags, uint32_t groupFlags, b2ParticleColor color )
{
	b2Polygon box = b2MakeBox( halfWidth, halfHeight );
	b2ParticleGroupDef groupDef = b2DefaultParticleGroupDef();
	groupDef.shape = b2MakeProxy( box.vertices, box.count, 0.0f );
	groupDef.position = center;
	groupDef.flags = flags;
	groupDef.groupFlags = groupFlags;
	groupDef.color = color;
	return b2CreateParticleGroup( systemId, &groupDef );
}

static b2ParticleGroupId CreateCircle( b2ParticleSystemId systemId, b2Vec2 center, float radius, uint32_t flags,
									   uint32_t groupFlags, b2ParticleColor color )
{
	b2Vec2 origin = b2Vec2_zero;
	b2ParticleGroupDef groupDef = b2DefaultParticleGroupDef();
	groupDef.shape = b2MakeProxy( &origin, 1, radius );
	groupDef.position = center;
	groupDef.flags = flags;
	groupDef.groupFlags = groupFlags;
	groupDef.color = color;
	return b2CreateParticleGroup( systemId, &groupDef );
}

static b2BodyId CreateDynamicBox( b2WorldId worldId, b2Vec2 position, float halfWidth, float halfHeight, float density )
{
	b2BodyDef bodyDef = b2DefaultBodyDef();
	bodyDef.type = b2_dynamicBody;
	bodyDef.position = (b2Pos){ position.x, position.y };
	b2BodyId bodyId = b2CreateBody( worldId, &bodyDef );
	b2ShapeDef shapeDef = b2DefaultShapeDef();
	shapeDef.density = density;
	b2Polygon box = b2MakeBox( halfWidth, halfHeight );
	b2CreatePolygonShape( bodyId, &shapeDef, &box );
	return bodyId;
}

// As the LiquidFun DamBreak test
static void CreateDamBreak( ParticleScene* scene )
{
	CreateContainer( scene->worldId, 2.0f, 4.0f );
	b2ParticleSystemId systemId = CreateSystem( scene, 0.04f );
	CreateBox( systemId, (b2Vec2){ -1.2f, 1.3f }, 0.75f, 1.25f, b2_waterParticle, 0, MakeColor( 40, 120, 255 ) );
}

// As the LiquidFun Faucet test: an emitter with particle lifetimes and a maximum particle count with
// destruction by age.
static void CreateFaucet( ParticleScene* scene )
{
	CreateContainer( scene->worldId, 2.0f, 4.0f );

	b2BodyDef bodyDef = b2DefaultBodyDef();
	b2BodyId groundId = b2CreateBody( scene->worldId, &bodyDef );
	b2ShapeDef shapeDef = b2DefaultShapeDef();
	b2Segment spout = { { -2.0f, 3.0f }, { -1.3f, 3.0f } };
	b2CreateSegmentShape( groundId, &shapeDef, &spout );
	b2Polygon cup = b2MakeOffsetBox( 0.05f, 0.4f, (b2Vec2){ 0.5f, 0.4f }, b2Rot_identity );
	b2CreatePolygonShape( groundId, &shapeDef, &cup );

	b2ParticleSystemDef systemDef = b2DefaultParticleSystemDef();
	systemDef.radius = 0.04f;
	systemDef.maxCount = 1200;
	systemDef.destroyByAge = true;
	scene->systemId = b2CreateParticleSystem( scene->worldId, &systemDef );
}

static void UpdateFaucet( ParticleScene* scene )
{
	for ( int i = 0; i < 8; ++i )
	{
		b2ParticleDef particleDef = b2DefaultParticleDef();
		particleDef.position =
			(b2Vec2){ -1.9f + SceneRandom( scene, 0.0f, 0.1f ), 3.3f + SceneRandom( scene, -0.15f, 0.15f ) };
		particleDef.velocity = (b2Vec2){ 3.0f, SceneRandom( scene, -0.2f, 0.2f ) };
		particleDef.lifetime = SceneRandom( scene, 2.0f, 5.0f );
		uint8_t shade = (uint8_t)( 128 + ( scene->emitted % 128 ) );
		particleDef.color = MakeColor( 40, shade, 255 );
		b2ParticleSystem_CreateParticle( scene->systemId, &particleDef );
		scene->emitted += 1;
	}
}

// Water with an elastic group, a rigid solid group, a spring group and floating bodies
static void CreateSoup( ParticleScene* scene )
{
	CreateContainer( scene->worldId, 2.5f, 4.0f );
	b2ParticleSystemId systemId = CreateSystem( scene, 0.04f );
	CreateBox( systemId, (b2Vec2){ 0.0f, 0.65f }, 2.45f, 0.6f, b2_waterParticle, 0, MakeColor( 40, 120, 255 ) );
	CreateBox( systemId, (b2Vec2){ -1.2f, 2.2f }, 0.3f, 0.3f, b2_elasticParticle, 0, MakeColor( 60, 220, 60 ) );
	CreateCircle( systemId, (b2Vec2){ 0.3f, 2.6f }, 0.3f, b2_waterParticle,
				  b2_rigidParticleGroup | b2_solidParticleGroup, MakeColor( 230, 60, 60 ) );

	b2Vec2 points[2] = { { -0.35f, 0.0f }, { 0.35f, 0.0f } };
	b2ParticleGroupDef groupDef = b2DefaultParticleGroupDef();
	groupDef.shape = b2MakeProxy( points, 2, 0.12f );
	groupDef.position = (b2Vec2){ 1.5f, 2.2f };
	groupDef.rotation = b2MakeRot( 0.4f );
	groupDef.flags = b2_springParticle;
	groupDef.color = MakeColor( 240, 200, 40 );
	b2CreateParticleGroup( systemId, &groupDef );

	scene->bodyId = CreateDynamicBox( scene->worldId, (b2Vec2){ -2.0f, 2.8f }, 0.25f, 0.15f, 0.5f );

	b2BodyDef bodyDef = b2DefaultBodyDef();
	bodyDef.type = b2_dynamicBody;
	bodyDef.position = (b2Pos){ 1.0f, 3.4f };
	b2BodyId circleId = b2CreateBody( scene->worldId, &bodyDef );
	b2ShapeDef shapeDef = b2DefaultShapeDef();
	shapeDef.density = 0.6f;
	b2Circle circle = { { 0.0f, 0.0f }, 0.2f };
	b2CreateCircleShape( circleId, &shapeDef, &circle );
}

// Viscous fluid poured on a ramp
static void CreateViscous( ParticleScene* scene )
{
	b2BodyId groundId = CreateContainer( scene->worldId, 2.0f, 4.0f );
	b2ShapeDef shapeDef = b2DefaultShapeDef();
	b2Polygon ramp = b2MakeOffsetBox( 1.3f, 0.05f, (b2Vec2){ 0.4f, 1.6f }, b2MakeRot( -0.35f ) );
	b2CreatePolygonShape( groundId, &shapeDef, &ramp );

	b2ParticleSystemId systemId = CreateSystem( scene, 0.04f );
	b2ParticleSystem_SetViscousStrength( systemId, 0.5f );
	CreateBox( systemId, (b2Vec2){ -0.6f, 3.0f }, 0.45f, 0.45f, b2_viscousParticle, 0, MakeColor( 200, 120, 40 ) );
}

// Powder falling on a wedge
static void CreatePowder( ParticleScene* scene )
{
	b2BodyId groundId = CreateContainer( scene->worldId, 2.0f, 4.0f );
	b2ShapeDef shapeDef = b2DefaultShapeDef();
	b2Vec2 wedge[3] = { { -0.6f, 0.0f }, { 0.6f, 0.0f }, { 0.0f, 0.8f } };
	b2Hull hull = b2ComputeHull( wedge, 3 );
	b2Polygon polygon = b2MakePolygon( &hull, 0.0f );
	b2CreatePolygonShape( groundId, &shapeDef, &polygon );

	b2ParticleSystemId systemId = CreateSystem( scene, 0.04f );
	CreateBox( systemId, (b2Vec2){ 0.0f, 2.6f }, 0.7f, 0.7f, b2_powderParticle, 0, MakeColor( 220, 190, 120 ) );
}

// As the LiquidFun ParticlesSurfaceTension test
static void CreateSurfaceTension( ParticleScene* scene )
{
	CreateContainer( scene->worldId, 2.0f, 4.0f );
	b2ParticleSystemId systemId = CreateSystem( scene, 0.04f );
	uint32_t flags = b2_tensileParticle | b2_colorMixingParticle;
	CreateCircle( systemId, (b2Vec2){ -1.0f, 2.5f }, 0.4f, flags, 0, MakeColor( 255, 60, 60 ) );
	CreateCircle( systemId, (b2Vec2){ 0.2f, 3.0f }, 0.35f, flags, 0, MakeColor( 60, 255, 60 ) );
	CreateBox( systemId, (b2Vec2){ 1.2f, 2.0f }, 0.35f, 0.35f, flags, 0, MakeColor( 60, 60, 255 ) );
}

// As the LiquidFun WaveMachine test: a motorized box full of water
static void CreateWaveMachine( ParticleScene* scene )
{
	b2BodyDef bodyDef = b2DefaultBodyDef();
	b2BodyId groundId = b2CreateBody( scene->worldId, &bodyDef );

	bodyDef.type = b2_dynamicBody;
	bodyDef.enableSleep = false;
	bodyDef.position = (b2Pos){ 0.0f, 1.0f };
	b2BodyId bodyId = b2CreateBody( scene->worldId, &bodyDef );
	b2ShapeDef shapeDef = b2DefaultShapeDef();
	shapeDef.density = 5.0f;
	b2Polygon walls[4] = {
		b2MakeOffsetBox( 0.05f, 1.0f, (b2Vec2){ 2.0f, 0.0f }, b2Rot_identity ),
		b2MakeOffsetBox( 0.05f, 1.0f, (b2Vec2){ -2.0f, 0.0f }, b2Rot_identity ),
		b2MakeOffsetBox( 2.0f, 0.05f, (b2Vec2){ 0.0f, 1.0f }, b2Rot_identity ),
		b2MakeOffsetBox( 2.0f, 0.05f, (b2Vec2){ 0.0f, -1.0f }, b2Rot_identity ),
	};
	for ( int i = 0; i < 4; ++i )
	{
		b2CreatePolygonShape( bodyId, &shapeDef, walls + i );
	}

	b2RevoluteJointDef jointDef = b2DefaultRevoluteJointDef();
	jointDef.base.bodyIdA = groundId;
	jointDef.base.bodyIdB = bodyId;
	jointDef.base.localFrameA.p = (b2Vec2){ 0.0f, 1.0f };
	jointDef.base.localFrameB.p = b2Vec2_zero;
	jointDef.enableMotor = true;
	jointDef.maxMotorTorque = 1.0e7f;
	jointDef.motorSpeed = 0.0f;
	scene->jointId = b2CreateRevoluteJoint( scene->worldId, &jointDef );
	scene->bodyId = bodyId;

	b2ParticleSystemId systemId = CreateSystem( scene, 0.04f );
	b2ParticleSystem_SetDampingStrength( systemId, 0.2f );
	CreateBox( systemId, (b2Vec2){ 0.0f, 1.0f }, 1.8f, 0.6f, b2_waterParticle, 0, MakeColor( 40, 120, 255 ) );
}

static void UpdateWaveMachine( ParticleScene* scene )
{
	b2RevoluteJoint_SetTargetMotorSpeed( scene->jointId, 0.05f * cosf( scene->time ) * B2_PI );
}

// A barrier wall stops fast water that would pass through plain wall particles
static void CreateBarrier( ParticleScene* scene )
{
	CreateContainer( scene->worldId, 2.0f, 3.0f );
	b2ParticleSystemId systemId = CreateSystem( scene, 0.04f );

	b2Vec2 points[64];
	int count = 0;
	float stride = 0.75f * 0.08f;
	for ( float y = 0.03f; y < 2.6f && count < 64; y += 0.5f * stride + 0.01f )
	{
		points[count++] = (b2Vec2){ 0.0f, y };
	}

	b2ParticleGroupDef groupDef = b2DefaultParticleGroupDef();
	groupDef.positions = points;
	groupDef.positionCount = count;
	groupDef.flags = b2_barrierParticle | b2_wallParticle;
	groupDef.color = MakeColor( 200, 200, 200 );
	b2CreateParticleGroup( systemId, &groupDef );

	b2ParticleGroupDef waterDef = b2DefaultParticleGroupDef();
	b2Polygon box = b2MakeBox( 0.6f, 0.8f );
	waterDef.shape = b2MakeProxy( box.vertices, box.count, 0.0f );
	waterDef.position = (b2Vec2){ -1.2f, 0.9f };
	waterDef.linearVelocity = (b2Vec2){ 8.0f, 0.0f };
	waterDef.color = MakeColor( 40, 120, 255 );
	b2CreateParticleGroup( systemId, &waterDef );
}

static void CreateColorMixing( ParticleScene* scene )
{
	CreateContainer( scene->worldId, 2.0f, 3.0f );
	b2ParticleSystemId systemId = CreateSystem( scene, 0.04f );
	b2ParticleColor colors[4] = { MakeColor( 255, 0, 0 ), MakeColor( 0, 255, 0 ), MakeColor( 0, 0, 255 ),
								  MakeColor( 255, 255, 0 ) };
	for ( int i = 0; i < 4; ++i )
	{
		CreateBox( systemId, (b2Vec2){ -1.5f + 1.0f * i, 1.2f + 0.3f * ( i & 1 ) }, 0.45f, 0.6f, b2_colorMixingParticle,
				   0, colors[i] );
	}
}

// Groups made from every kind of region: circle, capsule, polygon, rounded polygon and explicit
// positions, as the LiquidFun PolygonParticles and DrawingParticles tests
static void CreatePointillism( ParticleScene* scene )
{
	CreateContainer( scene->worldId, 2.5f, 4.0f );
	b2ParticleSystemId systemId = CreateSystem( scene, 0.04f );
	CreateBox( systemId, (b2Vec2){ 0.0f, 0.35f }, 2.45f, 0.3f, b2_waterParticle, 0, MakeColor( 40, 120, 255 ) );

	CreateCircle( systemId, (b2Vec2){ -1.8f, 2.4f }, 0.35f, b2_waterParticle,
				  b2_rigidParticleGroup | b2_solidParticleGroup, MakeColor( 230, 60, 60 ) );

	b2Vec2 capsule[2] = { { -0.3f, 0.0f }, { 0.3f, 0.0f } };
	b2ParticleGroupDef groupDef = b2DefaultParticleGroupDef();
	groupDef.shape = b2MakeProxy( capsule, 2, 0.15f );
	groupDef.position = (b2Vec2){ -0.8f, 3.0f };
	groupDef.rotation = b2MakeRot( 0.5f );
	groupDef.flags = b2_elasticParticle;
	groupDef.color = MakeColor( 60, 220, 60 );
	b2CreateParticleGroup( systemId, &groupDef );

	b2Vec2 hexagon[6];
	for ( int i = 0; i < 6; ++i )
	{
		float angle = 2.0f * B2_PI * i / 6.0f;
		hexagon[i] = (b2Vec2){ 0.35f * cosf( angle ), 0.35f * sinf( angle ) };
	}
	groupDef = b2DefaultParticleGroupDef();
	groupDef.shape = b2MakeProxy( hexagon, 6, 0.0f );
	groupDef.position = (b2Vec2){ 0.4f, 3.0f };
	groupDef.flags = b2_springParticle;
	groupDef.color = MakeColor( 60, 60, 230 );
	b2CreateParticleGroup( systemId, &groupDef );

	b2Polygon rounded = b2MakeRoundedBox( 0.25f, 0.15f, 0.08f );
	groupDef = b2DefaultParticleGroupDef();
	groupDef.shape = b2MakeProxy( rounded.vertices, rounded.count, rounded.radius );
	groupDef.position = (b2Vec2){ 1.7f, 3.0f };
	groupDef.flags = b2_waterParticle;
	groupDef.groupFlags = b2_solidParticleGroup;
	groupDef.color = MakeColor( 250, 150, 30 );
	b2CreateParticleGroup( systemId, &groupDef );

	// A spiral of explicit positions
	b2Vec2 spiral[120];
	for ( int i = 0; i < 120; ++i )
	{
		float t = 0.12f * i;
		float r = 0.05f + 0.06f * t;
		spiral[i] = (b2Vec2){ r * cosf( t ), r * sinf( t ) };
	}
	groupDef = b2DefaultParticleGroupDef();
	groupDef.positions = spiral;
	groupDef.positionCount = 120;
	groupDef.position = (b2Vec2){ 0.0f, 1.8f };
	groupDef.flags = b2_elasticParticle;
	groupDef.color = MakeColor( 180, 60, 200 );
	b2CreateParticleGroup( systemId, &groupDef );
}

// Static pressure particles are less compressible than water
static void CreateStaticPressure( ParticleScene* scene )
{
	b2BodyId groundId = CreateContainer( scene->worldId, 2.0f, 4.0f );
	b2ShapeDef shapeDef = b2DefaultShapeDef();
	b2Polygon divider = b2MakeOffsetBox( 0.05f, 2.0f, (b2Vec2){ 0.0f, 2.0f }, b2Rot_identity );
	b2CreatePolygonShape( groundId, &shapeDef, &divider );

	b2ParticleSystemId systemId = CreateSystem( scene, 0.04f );
	CreateBox( systemId, (b2Vec2){ -1.0f, 1.3f }, 0.9f, 1.2f, b2_staticPressureParticle, 0, MakeColor( 240, 120, 40 ) );
	CreateBox( systemId, (b2Vec2){ 1.0f, 1.3f }, 0.9f, 1.2f, b2_waterParticle, 0, MakeColor( 40, 120, 255 ) );
	scene->bodyId = CreateDynamicBox( scene->worldId, (b2Vec2){ -1.0f, 3.2f }, 0.4f, 0.2f, 2.0f );
}

// Reactive spring particles stick together when they touch
static void CreateReactive( ParticleScene* scene )
{
	CreateContainer( scene->worldId, 2.0f, 4.0f );
	b2ParticleSystemDef systemDef = b2DefaultParticleSystemDef();
	systemDef.radius = 0.04f;
	systemDef.maxCount = 1000;
	scene->systemId = b2CreateParticleSystem( scene->worldId, &systemDef );
	CreateCircle( scene->systemId, (b2Vec2){ 0.0f, 0.6f }, 0.5f, b2_wallParticle, b2_rigidParticleGroup,
				  MakeColor( 120, 120, 120 ) );
}

static void UpdateReactive( ParticleScene* scene )
{
	for ( int i = 0; i < 2; ++i )
	{
		b2ParticleDef particleDef = b2DefaultParticleDef();
		particleDef.position = (b2Vec2){ SceneRandom( scene, -1.5f, 1.5f ), 3.7f };
		particleDef.velocity = (b2Vec2){ 0.0f, -1.0f };
		particleDef.flags = b2_springParticle | b2_reactiveParticle;
		particleDef.color = MakeColor( 255, (uint8_t)( 100 + scene->emitted % 150 ), 60 );
		b2ParticleSystem_CreateParticle( scene->systemId, &particleDef );
		scene->emitted += 1;
	}
}

// Not LiquidFun: gum and mud. A gum blob hangs under a ledge, a kinematic foot stamps into a gum puddle
// and pulls strings out of it, a dynamic box lands on gum and mud sticks to the right wall.
static void CreateGum( ParticleScene* scene )
{
	b2BodyId groundId = CreateContainer( scene->worldId, 3.0f, 4.0f );
	b2ShapeDef shapeDef = b2DefaultShapeDef();
	b2Polygon ledge = b2MakeOffsetBox( 0.7f, 0.1f, (b2Vec2){ -2.0f, 3.1f }, b2Rot_identity );
	b2CreatePolygonShape( groundId, &shapeDef, &ledge );

	// The foot
	b2BodyDef bodyDef = b2DefaultBodyDef();
	bodyDef.type = b2_kinematicBody;
	bodyDef.position = (b2Pos){ 0.6f, 1.6f };
	scene->bodyId = b2CreateBody( scene->worldId, &bodyDef );
	b2Polygon foot = b2MakeRoundedBox( 0.35f, 0.1f, 0.03f );
	b2CreatePolygonShape( scene->bodyId, &shapeDef, &foot );

	// A box that lands on gum
	bodyDef.type = b2_dynamicBody;
	bodyDef.position = (b2Pos){ -1.2f, 1.2f };
	b2BodyId boxId = b2CreateBody( scene->worldId, &bodyDef );
	b2Polygon box = b2MakeBox( 0.2f, 0.2f );
	shapeDef.density = 2.0f;
	b2CreatePolygonShape( boxId, &shapeDef, &box );

	b2ParticleSystemId systemId = CreateSystem( scene, 0.04f );
	uint32_t gum = b2_gumParticle | b2_adhesiveParticle;
	b2ParticleColor pink = MakeColor( 235, 90, 170 );
	// Thrown at the ledge
	b2Polygon blob = b2MakeBox( 0.45f, 0.24f );
	b2ParticleGroupDef groupDef = b2DefaultParticleGroupDef();
	groupDef.shape = b2MakeProxy( blob.vertices, blob.count, 0.0f );
	groupDef.position = (b2Vec2){ -2.0f, 2.5f };
	groupDef.linearVelocity = (b2Vec2){ 0.0f, 3.0f };
	groupDef.flags = gum;
	groupDef.color = pink;
	b2CreateParticleGroup( systemId, &groupDef );
	CreateBox( systemId, (b2Vec2){ 0.6f, 0.14f }, 0.6f, 0.14f, gum, 0, pink );
	CreateBox( systemId, (b2Vec2){ -1.2f, 0.1f }, 0.35f, 0.1f, gum, 0, MakeColor( 200, 60, 140 ) );

	// Mud: adhesive and viscous, no bonds, thrown at the right wall
	b2Polygon mud = b2MakeBox( 0.25f, 0.4f );
	groupDef.shape = b2MakeProxy( mud.vertices, mud.count, 0.0f );
	groupDef.position = (b2Vec2){ 2.3f, 2.6f };
	groupDef.linearVelocity = (b2Vec2){ 3.0f, 0.0f };
	groupDef.flags = b2_adhesiveParticle | b2_viscousParticle;
	groupDef.color = MakeColor( 120, 80, 40 );
	b2CreateParticleGroup( systemId, &groupDef );
}

// The foot moves down into the puddle and back up with a period of 4 seconds
static void UpdateGum( ParticleScene* scene )
{
	float omega = 0.5f * B2_PI;
	float speed = -0.65f * omega * sinf( omega * scene->time );
	b2Body_SetLinearVelocity( scene->bodyId, (b2Vec2){ 0.0f, speed } );
}

void CreateParticleScene( ParticleScene* scene, b2WorldId worldId, ParticleSceneType type )
{
	*scene = (ParticleScene){ 0 };
	scene->type = type;
	scene->worldId = worldId;
	scene->random = 12345u;
	scene->bodyId = b2_nullBodyId;
	scene->jointId = b2_nullJointId;

	switch ( type )
	{
		case e_particleDamBreak:
			CreateDamBreak( scene );
			break;
		case e_particleFaucet:
			CreateFaucet( scene );
			break;
		case e_particleSoup:
			CreateSoup( scene );
			break;
		case e_particleViscous:
			CreateViscous( scene );
			break;
		case e_particlePowder:
			CreatePowder( scene );
			break;
		case e_particleSurfaceTension:
			CreateSurfaceTension( scene );
			break;
		case e_particleWaveMachine:
			CreateWaveMachine( scene );
			break;
		case e_particleBarrier:
			CreateBarrier( scene );
			break;
		case e_particleColorMixing:
			CreateColorMixing( scene );
			break;
		case e_particlePointillism:
			CreatePointillism( scene );
			break;
		case e_particleStaticPressure:
			CreateStaticPressure( scene );
			break;
		case e_particleReactive:
			CreateReactive( scene );
			break;
		case e_particleGum:
			CreateGum( scene );
			break;
		default:
			break;
	}
}

void UpdateParticleScene( ParticleScene* scene, float timeStep )
{
	switch ( scene->type )
	{
		case e_particleFaucet:
			UpdateFaucet( scene );
			break;
		case e_particleWaveMachine:
			UpdateWaveMachine( scene );
			break;
		case e_particleReactive:
			if ( scene->emitted < 600 )
			{
				UpdateReactive( scene );
			}
			break;
		case e_particleGum:
			UpdateGum( scene );
			break;
		default:
			break;
	}

	scene->time += timeStep;
}
