// SPDX-FileCopyrightText: 2026 Erin Catto
// SPDX-License-Identifier: MIT

#include "arena_allocator.h"
#include "core.h"
#include "particle_system.h"
#include "physics_world.h"

#include "box2d/box2d.h"
#include "box2d/collision.h"
#include "box2d/constants.h"
#include "box2d/particle.h"

#include <math.h>

// Groups are index sets: membership is groupIndices[i]. Unlike LiquidFun, group particles are not a
// contiguous index range, so per group work scans all particles filtered by the group index.

b2ParticleGroupDef b2DefaultParticleGroupDef( void )
{
	b2ParticleGroupDef def = { 0 };
	def.rotation = b2Rot_identity;
	def.strength = 1.0f;
	def.internalValue = B2_SECRET_COOKIE;
	return def;
}

b2ParticleGroup* b2GetParticleGroupFromId( b2ParticleGroupId groupId )
{
	B2_ASSERT( b2ParticleGroup_IsValid( groupId ) );
	b2World* world = b2GetWorld( groupId.world0 );
	return b2Array_Get( world->particleGroups, groupId.index1 - 1 );
}

static b2ParticleSystem* b2GetGroupSystem( b2World* world, b2ParticleGroup* group )
{
	return b2Array_Get( world->particleSystems, group->systemId );
}

bool b2ParticleGroup_IsValid( b2ParticleGroupId id )
{
	b2World* world = b2TryGetWorld( id.world0 );
	if ( world == NULL || world->inUse == false || world->worldId != id.world0 )
	{
		return false;
	}

	int groupId = id.index1 - 1;
	if ( groupId < 0 || world->particleGroups.count <= groupId )
	{
		return false;
	}

	b2ParticleGroup* group = world->particleGroups.data + groupId;
	if ( group->id == B2_NULL_INDEX )
	{
		return false;
	}

	B2_ASSERT( group->id == groupId );
	return id.generation == group->generation;
}

void b2DestroyParticleGroupInternal( b2World* world, b2ParticleSystem* system, b2ParticleGroup* group )
{
	B2_ASSERT( group->systemId == system->id );

	int localIndex = group->localIndex;
	int movedIndex = b2Array_RemoveSwap( system->groupIds, localIndex );
	if ( movedIndex != B2_NULL_INDEX )
	{
		b2ParticleGroup* movedGroup = b2Array_Get( world->particleGroups, system->groupIds.data[localIndex] );
		movedGroup->localIndex = localIndex;
	}

	system->needsUpdateAllGroupFlags = true;

	int id = group->id;
	group->id = B2_NULL_INDEX;
	b2FreeId( &world->particleGroupIdPool, id );
}

// Is the local point inside the convex region of the group definition? As LiquidFun TestPoint.
bool b2TestPointInProxy( const b2ShapeProxy* proxy, const b2Polygon* polygon, b2Vec2 point )
{
	if ( proxy->count == 1 )
	{
		b2Circle circle = { proxy->points[0], proxy->radius };
		return b2PointInCircle( &circle, point );
	}

	if ( proxy->count == 2 )
	{
		b2Capsule capsule = { proxy->points[0], proxy->points[1], proxy->radius };
		return b2PointInCapsule( &capsule, point );
	}

	if ( polygon->radius > 0.0f )
	{
		// Rounded polygon
		return b2PointInPolygon( polygon, point );
	}

	// As LiquidFun b2PolygonShape::TestPoint
	for ( int i = 0; i < polygon->count; ++i )
	{
		float dot = b2Dot( polygon->normals[i], b2Sub( point, polygon->vertices[i] ) );
		if ( dot > 0.0f )
		{
			return false;
		}
	}

	return true;
}

// The polygon of a proxy with three or more points. Empty for circles and capsules.
b2Polygon b2MakeProxyPolygon( const b2ShapeProxy* proxy )
{
	b2Polygon polygon = { 0 };
	if ( proxy->count >= 3 )
	{
		b2Hull hull = b2ComputeHull( proxy->points, proxy->count );
		if ( hull.count == 0 )
		{
			B2_ASSERT( false );
			return polygon;
		}

		polygon = b2MakePolygon( &hull, proxy->radius );
	}
	return polygon;
}

// As LiquidFun CreateParticleForGroup
static void b2CreateParticleForGroup( b2World* world, b2ParticleSystem* system, const b2ParticleGroupDef* def,
									  b2Transform transform, b2Vec2 localPoint, int groupIndex )
{
	b2ParticleDef particleDef = b2DefaultParticleDef();
	particleDef.flags = def->flags;
	particleDef.position = b2TransformPoint( transform, localPoint );
	particleDef.velocity =
		b2Add( def->linearVelocity, b2CrossSV( def->angularVelocity, b2Sub( particleDef.position, def->position ) ) );
	particleDef.color = def->color;
	particleDef.lifetime = def->lifetime;
	particleDef.userData = def->userData;
	b2CreateParticleInternal( world, system, &particleDef, groupIndex );
}

// As LiquidFun CreateParticlesStrokeShapeForGroup, for a segment: a two point proxy without radius
static void b2StrokeProxyForGroup( b2World* world, b2ParticleSystem* system, const b2ParticleGroupDef* def,
								   b2Transform transform, int groupIndex )
{
	float stride = def->stride;
	if ( stride == 0.0f )
	{
		stride = b2GetParticleStride( system );
	}

	b2Vec2 vertex1 = def->shape.points[0];
	b2Vec2 vertex2 = def->shape.points[1];
	b2Vec2 d = b2Sub( vertex2, vertex1 );
	float edgeLength = b2Length( d );
	float positionOnEdge = 0.0f;
	while ( positionOnEdge < edgeLength )
	{
		b2Vec2 p = b2MulAdd( vertex1, positionOnEdge / edgeLength, d );
		b2CreateParticleForGroup( world, system, def, transform, p, groupIndex );
		positionOnEdge += stride;
	}
}

// As LiquidFun CreateParticlesFillShapeForGroup
static void b2FillProxyForGroup( b2World* world, b2ParticleSystem* system, const b2ParticleGroupDef* def,
								 b2Transform transform, int groupIndex )
{
	const b2ShapeProxy* proxy = &def->shape;
	b2Polygon polygon = b2MakeProxyPolygon( proxy );
	if ( proxy->count >= 3 && polygon.count == 0 )
	{
		return;
	}

	float stride = def->stride;
	if ( stride == 0.0f )
	{
		stride = b2GetParticleStride( system );
	}

	b2AABB aabb = b2MakeAABB( proxy->points, proxy->count, proxy->radius );
	if ( proxy->count >= 3 && proxy->radius == 0.0f )
	{
		// As the LiquidFun polygon AABB, which includes the polygon skin b2_polygonRadius. This adds the
		// lattice points on the upper boundary of the polygon.
		float skin = 2.0f * B2_LINEAR_SLOP;
		aabb.lowerBound = b2Sub( aabb.lowerBound, (b2Vec2){ skin, skin } );
		aabb.upperBound = b2Add( aabb.upperBound, (b2Vec2){ skin, skin } );
	}

	for ( float y = floorf( aabb.lowerBound.y / stride ) * stride; y < aabb.upperBound.y; y += stride )
	{
		for ( float x = floorf( aabb.lowerBound.x / stride ) * stride; x < aabb.upperBound.x; x += stride )
		{
			b2Vec2 p = { x, y };
			if ( b2TestPointInProxy( proxy, &polygon, p ) )
			{
				b2CreateParticleForGroup( world, system, def, transform, p, groupIndex );
			}
		}
	}
}

// Allocate a group without particles, as LiquidFun CreateParticleGroup with an empty definition
static b2ParticleGroup* b2AllocParticleGroup( b2World* world, b2ParticleSystem* system, float strength, void* userData,
											  b2Transform transform )
{
	int groupIndex = b2AllocId( &world->particleGroupIdPool );
	if ( groupIndex == world->particleGroups.count )
	{
		b2Array_Push( world->particleGroups, (b2ParticleGroup){ 0 } );
	}
	else
	{
		B2_ASSERT( world->particleGroups.data[groupIndex].id == B2_NULL_INDEX );
	}

	b2ParticleGroup* group = b2Array_Get( world->particleGroups, groupIndex );
	uint16_t generation = group->generation;
	*group = (b2ParticleGroup){ 0 };
	group->id = groupIndex;
	group->generation = generation + 1;
	group->systemId = system->id;
	group->localIndex = system->groupIds.count;
	group->strength = strength;
	group->userData = userData;
	group->transform = transform;
	group->stamp = -1;
	b2Array_Push( system->groupIds, groupIndex );
	return group;
}

// Collect the particles of the given groups in index order. Returns the count. The caller frees the
// array with b2StackFree.
static int* b2CollectGroupParticles( b2World* world, b2ParticleSystem* system, int groupA, int groupB, int* countOut )
{
	int count = system->count;
	int* indices = b2StackAlloc( &world->stack, b2MaxInt( 1, count ) * (int)sizeof( int ), "group particles" );
	const int* groupIndices = system->buffers.groupIndices;
	int n = 0;
	for ( int i = 0; i < count; ++i )
	{
		int g = groupIndices[i];
		if ( g != B2_NULL_INDEX && ( g == groupA || g == groupB ) )
		{
			indices[n++] = i;
		}
	}
	*countOut = n;
	return indices;
}

// Create pairs and triads among the particles of one group (filter all) or between two groups
// (filter join), as LiquidFun UpdateContacts( true ) followed by UpdatePairsAndTriads.
static void b2ConnectGroupParticles( b2World* world, b2ParticleSystem* system, b2ParticleConnectionFilter filter,
									 int groupB )
{
	int groupA = filter.groupIndex;
	int count = 0;
	int* indices = b2CollectGroupParticles( world, system, groupA, groupB, &count );

	uint32_t setFlags = 0;
	for ( int k = 0; k < count; ++k )
	{
		setFlags |= system->buffers.flags[indices[k]];
	}

	if ( setFlags & ( B2_PARTICLE_PAIR_FLAGS | B2_PARTICLE_TRIAD_FLAGS | b2_gumParticle ) )
	{
		// Only pairs and gum bonds need the contacts
		b2Array( b2ParticleContact ) contacts = { 0 };
		if ( setFlags & B2_PARTICLE_PAIR_FLAGS ||
			 ( ( setFlags & b2_gumParticle ) && b2GetGumBondRange( system ) <= system->diameter ) )
		{
			b2FindParticleContactsInSet( world, system, indices, count, &contacts );
		}

		if ( setFlags & ( B2_PARTICLE_PAIR_FLAGS | B2_PARTICLE_TRIAD_FLAGS ) )
		{
			b2UpdatePairsAndTriads( world, system, filter, groupB, contacts.data, contacts.count );
		}

		// Not LiquidFun: gum is pre-bonded to its neighbours like spring pairs. The bond distance can
		// exceed the contact range (the diagonals of the fill lattice).
		if ( setFlags & b2_gumParticle )
		{
			float range = b2GetGumBondRange( system );
			if ( range > system->diameter )
			{
				b2Array( b2ParticleContact ) gumContacts = { 0 };
				b2FindParticleContactsInSetRange( world, system, indices, count, range, &gumContacts );
				b2CreateGumBonds( world, system, &filter, groupB, gumContacts.data, gumContacts.count );
				b2Array_Destroy( gumContacts );
			}
			else
			{
				b2CreateGumBonds( world, system, &filter, groupB, contacts.data, contacts.count );
			}
		}

		b2Array_Destroy( contacts );
	}

	b2StackFree( &world->stack, indices );
}

// As LiquidFun JoinParticleGroups. The particles of group B move to group A, which keeps its index
// set semantics: no particles are moved in the buffers.
static void b2JoinParticleGroupsInternal( b2World* world, b2ParticleSystem* system, b2ParticleGroup* groupA,
										  b2ParticleGroup* groupB )
{
	B2_ASSERT( groupA != groupB );

	// Create pairs and triads connecting groupA and groupB.
	b2ParticleConnectionFilter filter = { b2_particleConnectJoin, groupA->id };
	b2ConnectGroupParticles( world, system, filter, groupB->id );

	int count = system->count;
	int* groupIndices = system->buffers.groupIndices;
	int idA = groupA->id;
	int idB = groupB->id;
	for ( int i = 0; i < count; i++ )
	{
		if ( groupIndices[i] == idB )
		{
			groupIndices[i] = idA;
		}
	}

	groupA->count += groupB->count;
	groupB->count = 0;

	uint32_t groupFlags = groupA->groupFlags | groupB->groupFlags;
	b2SetGroupFlagsInternal( system, groupA, groupFlags );
	b2SetGroupFlagsInternal( system, groupB, 0 );
	b2DestroyParticleGroupInternal( world, system, groupB );
	system->stamp += 1;
}

b2ParticleGroupId b2CreateParticleGroup( b2ParticleSystemId systemId, const b2ParticleGroupDef* def )
{
	B2_CHECK_DEF( def );
	B2_CHECK_INPUT_RETURN( b2IsValidVec2( def->position ), b2_nullParticleGroupId );
	B2_CHECK_INPUT_RETURN( b2IsNormalizedRot( def->rotation ), b2_nullParticleGroupId );
	B2_CHECK_INPUT_RETURN( 0 <= def->shape.count && def->shape.count <= B2_MAX_POLYGON_VERTICES,
						   b2_nullParticleGroupId );
	B2_CHECK_INPUT_RETURN( def->stride >= 0.0f, b2_nullParticleGroupId );
	B2_CHECK_INPUT_RETURN( def->positionCount >= 0, b2_nullParticleGroupId );
	B2_CHECK_INPUT_RETURN( def->positionCount == 0 || def->positions != NULL, b2_nullParticleGroupId );
	B2_CHECK_INPUT_RETURN( ( def->groupFlags & b2_particleGroupInternalMask ) == 0, b2_nullParticleGroupId );

	B2_ASSERT( b2ParticleSystem_IsValid( systemId ) );
	b2World* world = b2GetWorldLocked( systemId.world0 );
	if ( world == NULL )
	{
		return b2_nullParticleGroupId;
	}

	b2ParticleSystem* system = b2Array_Get( world->particleSystems, systemId.index1 - 1 );

	int existingIndex = B2_NULL_INDEX;
	if ( B2_IS_NON_NULL( def->groupId ) )
	{
		b2ParticleGroup* existing = b2GetParticleGroupFromId( def->groupId );
		B2_ASSERT( existing->systemId == system->id );
		existingIndex = existing->id;
	}

	// As LiquidFun CreateParticleGroup. The group is allocated first and protected from destruction while
	// its particles are created, because the system may destroy old particles when it is full.
	b2Transform transform = { def->position, def->rotation };
	b2ParticleGroup* group = b2AllocParticleGroup( world, system, def->strength, def->userData, transform );
	group->groupFlags = b2_particleGroupBeingCreated;
	int groupIndex = group->id;

	if ( def->shape.count == 2 && def->shape.radius == 0.0f )
	{
		// LiquidFun edge shapes are stroked
		b2StrokeProxyForGroup( world, system, def, transform, groupIndex );
	}
	else if ( def->shape.count > 0 )
	{
		b2FillProxyForGroup( world, system, def, transform, groupIndex );
	}

	for ( int i = 0; i < def->positionCount; ++i )
	{
		b2CreateParticleForGroup( world, system, def, transform, def->positions[i], groupIndex );
	}

	group = b2Array_Get( world->particleGroups, groupIndex );
	b2SetGroupFlagsInternal( system, group, def->groupFlags );

	// Create pairs and triads between particles in the group. All particles of the new group have the
	// definition flags, so without pair or triad flags there is nothing to connect.
	if ( def->flags & ( B2_PARTICLE_PAIR_FLAGS | B2_PARTICLE_TRIAD_FLAGS | b2_gumParticle ) )
	{
		b2ParticleConnectionFilter filter = { b2_particleConnectAll, groupIndex };
		b2ConnectGroupParticles( world, system, filter, B2_NULL_INDEX );
	}
	system->stamp += 1;

	// The existing group may have been destroyed with its last particle if the system was full
	if ( existingIndex != B2_NULL_INDEX && b2ParticleGroup_IsValid( def->groupId ) )
	{
		b2ParticleGroup* existing = b2Array_Get( world->particleGroups, existingIndex );
		group = b2Array_Get( world->particleGroups, groupIndex );
		b2JoinParticleGroupsInternal( world, system, existing, group );
		group = existing;
		groupIndex = existingIndex;
	}

	return (b2ParticleGroupId){ groupIndex + 1, world->worldId, group->generation };
}

void b2DestroyParticleGroup( b2ParticleGroupId groupId )
{
	B2_ASSERT( b2ParticleGroup_IsValid( groupId ) );
	b2World* world = b2GetWorldLocked( groupId.world0 );
	if ( world == NULL )
	{
		return;
	}

	b2ParticleGroup* group = b2Array_Get( world->particleGroups, groupId.index1 - 1 );
	b2ParticleSystem* system = b2GetGroupSystem( world, group );

	// Destroy the particles. They are removed in the next step.
	int count = system->count;
	int* groupIndices = system->buffers.groupIndices;
	for ( int i = 0; i < count; ++i )
	{
		if ( groupIndices[i] == group->id )
		{
			b2SetParticleFlagsInternal( system, i, system->buffers.flags[i] | b2_zombieParticle );
			groupIndices[i] = B2_NULL_INDEX;
		}
	}

	group->count = 0;
	b2DestroyParticleGroupInternal( world, system, group );
	system->stamp += 1;
}

b2ParticleSystemId b2ParticleGroup_GetParticleSystem( b2ParticleGroupId groupId )
{
	b2ParticleGroup* group = b2GetParticleGroupFromId( groupId );
	b2World* world = b2GetWorld( groupId.world0 );
	b2ParticleSystem* system = b2GetGroupSystem( world, group );
	return (b2ParticleSystemId){ system->id + 1, groupId.world0, system->generation };
}

int b2ParticleGroup_GetParticleCount( b2ParticleGroupId groupId )
{
	b2ParticleGroup* group = b2GetParticleGroupFromId( groupId );
	return group->count;
}

uint32_t b2ParticleGroup_GetFlags( b2ParticleGroupId groupId )
{
	b2ParticleGroup* group = b2GetParticleGroupFromId( groupId );
	return group->groupFlags & ~b2_particleGroupInternalMask;
}

void b2ParticleGroup_SetFlags( b2ParticleGroupId groupId, uint32_t flags )
{
	B2_CHECK_INPUT( ( flags & b2_particleGroupInternalMask ) == 0 );
	B2_ASSERT( b2ParticleGroup_IsValid( groupId ) );
	b2World* world = b2GetWorldLocked( groupId.world0 );
	if ( world == NULL )
	{
		return;
	}

	b2ParticleGroup* group = b2Array_Get( world->particleGroups, groupId.index1 - 1 );
	b2ParticleSystem* system = b2GetGroupSystem( world, group );
	flags |= group->groupFlags & b2_particleGroupInternalMask;
	b2SetGroupFlagsInternal( system, group, flags );
}

void b2ParticleGroup_SetUserData( b2ParticleGroupId groupId, void* userData )
{
	b2ParticleGroup* group = b2GetParticleGroupFromId( groupId );
	group->userData = userData;
}

void* b2ParticleGroup_GetUserData( b2ParticleGroupId groupId )
{
	b2ParticleGroup* group = b2GetParticleGroupFromId( groupId );
	return group->userData;
}

// Compute the aggregates of all groups of a system in one ordered pass over the particles, as
// LiquidFun UpdateStatistics. Cached until the particle state changes.
void b2UpdateGroupStatistics( b2World* world, b2ParticleSystem* system )
{
	int groupCount = system->groupIds.count;
	if ( groupCount == 0 )
	{
		return;
	}

	typedef struct b2GroupAccumulator
	{
		float mass;
		b2Vec2 center;
		b2Vec2 linearVelocity;
		float inertia;
		float angularVelocity;
	} b2GroupAccumulator;

	b2GroupAccumulator* accumulators =
		b2StackAlloc( &world->stack, groupCount * (int)sizeof( b2GroupAccumulator ), "particle group stats" );
	for ( int i = 0; i < groupCount; ++i )
	{
		accumulators[i] = (b2GroupAccumulator){ 0 };
	}

	float m = b2GetParticleMass( system );
	int count = system->count;
	const int* groupIndices = system->buffers.groupIndices;
	const b2Vec2* positions = system->buffers.positions;
	const b2Vec2* velocities = system->buffers.velocities;
	b2ParticleGroup* groups = world->particleGroups.data;

	for ( int i = 0; i < count; ++i )
	{
		int groupIndex = groupIndices[i];
		if ( groupIndex == B2_NULL_INDEX )
		{
			continue;
		}

		b2GroupAccumulator* a = accumulators + groups[groupIndex].localIndex;
		a->mass += m;
		a->center = b2MulAdd( a->center, m, positions[i] );
		a->linearVelocity = b2MulAdd( a->linearVelocity, m, velocities[i] );
	}

	for ( int i = 0; i < groupCount; ++i )
	{
		b2GroupAccumulator* a = accumulators + i;
		if ( a->mass > 0.0f )
		{
			a->center = b2MulSV( 1.0f / a->mass, a->center );
			a->linearVelocity = b2MulSV( 1.0f / a->mass, a->linearVelocity );
		}
	}

	for ( int i = 0; i < count; ++i )
	{
		int groupIndex = groupIndices[i];
		if ( groupIndex == B2_NULL_INDEX )
		{
			continue;
		}

		b2GroupAccumulator* a = accumulators + groups[groupIndex].localIndex;
		b2Vec2 p = b2Sub( positions[i], a->center );
		b2Vec2 v = b2Sub( velocities[i], a->linearVelocity );
		a->inertia += m * b2Dot( p, p );
		a->angularVelocity += m * b2Cross( p, v );
	}

	for ( int i = 0; i < groupCount; ++i )
	{
		b2GroupAccumulator* a = accumulators + i;
		if ( a->inertia > 0.0f )
		{
			a->angularVelocity *= 1.0f / a->inertia;
		}

		b2ParticleGroup* group = b2Array_Get( world->particleGroups, system->groupIds.data[i] );
		group->mass = a->mass;
		group->center = a->center;
		group->linearVelocity = a->linearVelocity;
		group->inertia = a->inertia;
		group->angularVelocity = a->angularVelocity;
		group->stamp = system->stamp;
	}

	b2StackFree( &world->stack, accumulators );
}

static b2ParticleGroup* b2GetGroupWithStatistics( b2ParticleGroupId groupId )
{
	b2ParticleGroup* group = b2GetParticleGroupFromId( groupId );
	b2World* world = b2GetWorld( groupId.world0 );
	b2ParticleSystem* system = b2GetGroupSystem( world, group );
	if ( group->stamp != system->stamp )
	{
		B2_ASSERT( world->locked == false );
		b2UpdateGroupStatistics( world, system );
	}
	return group;
}

float b2ParticleGroup_GetMass( b2ParticleGroupId groupId )
{
	return b2GetGroupWithStatistics( groupId )->mass;
}

float b2ParticleGroup_GetInertia( b2ParticleGroupId groupId )
{
	return b2GetGroupWithStatistics( groupId )->inertia;
}

b2Vec2 b2ParticleGroup_GetCenter( b2ParticleGroupId groupId )
{
	return b2GetGroupWithStatistics( groupId )->center;
}

b2Vec2 b2ParticleGroup_GetLinearVelocity( b2ParticleGroupId groupId )
{
	return b2GetGroupWithStatistics( groupId )->linearVelocity;
}

float b2ParticleGroup_GetAngularVelocity( b2ParticleGroupId groupId )
{
	return b2GetGroupWithStatistics( groupId )->angularVelocity;
}

b2Transform b2ParticleGroup_GetTransform( b2ParticleGroupId groupId )
{
	b2ParticleGroup* group = b2GetParticleGroupFromId( groupId );
	return group->transform;
}

// The best fit rotation of the rest shapes of the group's elastic triads, as the per triad rotation of
// b2ParticleElasticStage summed over the triads before normalizing.
bool b2ParticleGroup_ComputeRotation( b2ParticleGroupId groupId, b2Rot* rotation )
{
	B2_ASSERT( b2ParticleGroup_IsValid( groupId ) );
	b2ParticleGroup* group = b2GetParticleGroupFromId( groupId );
	if ( group->groupFlags & b2_rigidParticleGroup )
	{
		*rotation = group->transform.q;
		return true;
	}

	b2World* world = b2GetWorld( groupId.world0 );
	b2ParticleSystem* system = b2GetGroupSystem( world, group );
	const b2Vec2* positions = system->buffers.positions;
	const int* groupIndices = system->buffers.groupIndices;
	const b2ParticleTriad* triads = system->triads.data;
	int triadCount = system->triads.count;
	int id = group->id;

	float sine = 0.0f;
	float cosine = 0.0f;
	int fitCount = 0;
	for ( int k = 0; k < triadCount; ++k )
	{
		const b2ParticleTriad* triad = triads + k;
		int a = triad->indexA;
		int b = triad->indexB;
		int c = triad->indexC;
		if ( ( triad->flags & b2_elasticParticle ) == 0 || groupIndices[a] != id || groupIndices[b] != id ||
			 groupIndices[c] != id )
		{
			continue;
		}

		b2Vec2 pa = positions[a];
		b2Vec2 pb = positions[b];
		b2Vec2 pc = positions[c];
		b2Vec2 midPoint = b2MulSV( 1.0f / 3.0f, b2Add( b2Add( pa, pb ), pc ) );
		pa = b2Sub( pa, midPoint );
		pb = b2Sub( pb, midPoint );
		pc = b2Sub( pc, midPoint );
		sine += b2Cross( triad->pa, pa ) + b2Cross( triad->pb, pb ) + b2Cross( triad->pc, pc );
		cosine += b2Dot( triad->pa, pa ) + b2Dot( triad->pb, pb ) + b2Dot( triad->pc, pc );
		fitCount += 1;
	}

	float lengthSquared = sine * sine + cosine * cosine;
	if ( fitCount == 0 || lengthSquared == 0.0f )
	{
		return false;
	}

	float invLength = 1.0f / sqrtf( lengthSquared );
	b2Rot fit = { cosine * invLength, sine * invLength };

	// The rest shapes are world aligned at creation, so they already contain the creation rotation
	*rotation = b2MulRot( fit, group->transform.q );
	return true;
}

// As LiquidFun b2ParticleGroup::ApplyForce
void b2ParticleGroup_ApplyForce( b2ParticleGroupId groupId, b2Vec2 force )
{
	B2_CHECK_INPUT( b2IsValidVec2( force ) );
	B2_ASSERT( b2ParticleGroup_IsValid( groupId ) );
	b2World* world = b2GetWorldLocked( groupId.world0 );
	if ( world == NULL )
	{
		return;
	}

	b2ParticleGroup* group = b2Array_Get( world->particleGroups, groupId.index1 - 1 );
	if ( group->count == 0 )
	{
		return;
	}

	b2ParticleSystem* system = b2GetGroupSystem( world, group );
	b2Vec2 distributedForce = b2MulSV( 1.0f / (float)group->count, force );
	if ( distributedForce.x == 0.0f && distributedForce.y == 0.0f )
	{
		return;
	}

	int count = system->count;
	const int* groupIndices = system->buffers.groupIndices;
	const uint32_t* flags = system->buffers.flags;
	b2Vec2* forces = system->buffers.forces;
	for ( int i = 0; i < count; ++i )
	{
		if ( groupIndices[i] == group->id && ( flags[i] & b2_wallParticle ) == 0 )
		{
			forces[i] = b2Add( forces[i], distributedForce );
		}
	}

	system->hasForce = true;
}

// As LiquidFun b2ParticleGroup::ApplyLinearImpulse
void b2ParticleGroup_ApplyLinearImpulse( b2ParticleGroupId groupId, b2Vec2 impulse )
{
	B2_CHECK_INPUT( b2IsValidVec2( impulse ) );
	B2_ASSERT( b2ParticleGroup_IsValid( groupId ) );
	b2World* world = b2GetWorldLocked( groupId.world0 );
	if ( world == NULL )
	{
		return;
	}

	b2ParticleGroup* group = b2Array_Get( world->particleGroups, groupId.index1 - 1 );
	if ( group->count == 0 )
	{
		return;
	}

	b2ParticleSystem* system = b2GetGroupSystem( world, group );
	float totalMass = (float)group->count * b2GetParticleMass( system );
	b2Vec2 velocityDelta = b2MulSV( 1.0f / totalMass, impulse );

	int count = system->count;
	const int* groupIndices = system->buffers.groupIndices;
	b2Vec2* velocities = system->buffers.velocities;
	for ( int i = 0; i < count; ++i )
	{
		if ( groupIndices[i] == group->id )
		{
			velocities[i] = b2Add( velocities[i], velocityDelta );
		}
	}

	system->stamp += 1;
}

// M2: join, split and other LiquidFun group functions

void b2JoinParticleGroups( b2ParticleGroupId groupIdA, b2ParticleGroupId groupIdB )
{
	B2_ASSERT( b2ParticleGroup_IsValid( groupIdA ) && b2ParticleGroup_IsValid( groupIdB ) );
	b2World* world = b2GetWorldLocked( groupIdA.world0 );
	if ( world == NULL )
	{
		return;
	}

	b2ParticleGroup* groupA = b2Array_Get( world->particleGroups, groupIdA.index1 - 1 );
	b2ParticleGroup* groupB = b2Array_Get( world->particleGroups, groupIdB.index1 - 1 );
	B2_CHECK_INPUT( groupA != groupB );
	B2_CHECK_INPUT( groupA->systemId == groupB->systemId );
	b2ParticleSystem* system = b2GetGroupSystem( world, groupA );
	b2JoinParticleGroupsInternal( world, system, groupA, groupB );
}

// As LiquidFun MergeParticleLists: insert list b between index 0 and 1 of list a
static void b2MergeParticleLists( int* lists, int* nexts, int* counts, int listA, int listB )
{
	B2_ASSERT( listA != listB );
	for ( int b = listB;; )
	{
		lists[b] = listA;
		int nextB = nexts[b];
		if ( nextB != B2_NULL_INDEX )
		{
			b = nextB;
		}
		else
		{
			nexts[b] = nexts[listA];
			break;
		}
	}

	nexts[listA] = listB;
	counts[listA] += counts[listB];
	counts[listB] = 0;
}

// As LiquidFun SplitParticleGroup. The connected components are found with the LiquidFun list merging
// over the contacts of the group. Instead of cloning particles into new groups, the particles of each
// component are moved to the new group, so particle indices, pairs, triads and handles are unchanged.
void b2SplitParticleGroup( b2ParticleGroupId groupId )
{
	B2_ASSERT( b2ParticleGroup_IsValid( groupId ) );
	b2World* world = b2GetWorldLocked( groupId.world0 );
	if ( world == NULL )
	{
		return;
	}

	int groupIndex = groupId.index1 - 1;
	b2ParticleGroup* group = b2Array_Get( world->particleGroups, groupIndex );
	b2ParticleSystem* system = b2GetGroupSystem( world, group );

	int particleCount = 0;
	int* indices = b2CollectGroupParticles( world, system, groupIndex, B2_NULL_INDEX, &particleCount );
	if ( particleCount == 0 )
	{
		b2StackFree( &world->stack, indices );
		return;
	}

	b2Array( b2ParticleContact ) contacts = { 0 };
	b2FindParticleContactsInSet( world, system, indices, particleCount, &contacts );

	// We create several linked lists. Each list represents a set of connected particles. Nodes are
	// local indices into indices.
	int* lists = b2StackAlloc( &world->stack, particleCount * (int)sizeof( int ), "split lists" );
	int* nexts = b2StackAlloc( &world->stack, particleCount * (int)sizeof( int ), "split nexts" );
	int* counts = b2StackAlloc( &world->stack, particleCount * (int)sizeof( int ), "split counts" );
	int* localIndices = b2StackAlloc( &world->stack, system->count * (int)sizeof( int ), "split map" );

	// As LiquidFun InitializeParticleLists
	for ( int i = 0; i < particleCount; i++ )
	{
		lists[i] = i;
		nexts[i] = B2_NULL_INDEX;
		counts[i] = 1;
		localIndices[indices[i]] = i;
	}

	// As LiquidFun MergeParticleListsInContact
	for ( int k = 0; k < contacts.count; k++ )
	{
		const b2ParticleContact* contact = contacts.data + k;
		int listA = lists[localIndices[contact->indexA]];
		int listB = lists[localIndices[contact->indexB]];
		if ( listA == listB )
		{
			continue;
		}

		// To minimize the cost of insertion, make sure listA is longer than listB.
		if ( counts[listA] < counts[listB] )
		{
			int t = listA;
			listA = listB;
			listB = t;
		}

		b2MergeParticleLists( lists, nexts, counts, listA, listB );
	}

	// As LiquidFun FindLongestParticleList
	int survivingList = 0;
	for ( int i = 0; i < particleCount; i++ )
	{
		if ( counts[survivingList] < counts[i] )
		{
			survivingList = i;
		}
	}

	// As LiquidFun MergeZombieParticleListNodes: zombies stay in the group
	const uint32_t* flags = system->buffers.flags;
	for ( int i = 0; i < particleCount; i++ )
	{
		if ( i != survivingList && ( flags[indices[i]] & b2_zombieParticle ) )
		{
			B2_ASSERT( lists[i] == i && counts[i] == 1 );
			lists[i] = survivingList;
			nexts[i] = nexts[survivingList];
			nexts[survivingList] = i;
			counts[survivingList] += 1;
			counts[i] = 0;
		}
	}

	// As LiquidFun CreateParticleGroupsFromParticleList
	uint32_t newGroupFlags = group->groupFlags & ~(uint32_t)b2_particleGroupInternalMask;
	void* userData = group->userData;
	bool splitOff = false;
	for ( int i = 0; i < particleCount; i++ )
	{
		if ( counts[i] == 0 || i == survivingList )
		{
			continue;
		}

		B2_ASSERT( lists[i] == i );
		b2ParticleGroup* newGroup = b2AllocParticleGroup( world, system, 1.0f, userData, b2Transform_identity );
		int newIndex = newGroup->id;
		int* groupIndices = system->buffers.groupIndices;
		for ( int node = i; node != B2_NULL_INDEX; node = nexts[node] )
		{
			groupIndices[indices[node]] = newIndex;
		}

		newGroup->count = counts[i];
		b2SetGroupFlagsInternal( system, newGroup, newGroupFlags );

		group = b2Array_Get( world->particleGroups, groupIndex );
		group->count -= counts[i];
		splitOff = true;
	}

	group = b2Array_Get( world->particleGroups, groupIndex );
	if ( splitOff && ( group->groupFlags & b2_solidParticleGroup ) )
	{
		// LiquidFun leaves zombie clones in the group, which schedules a depth update
		b2SetGroupFlagsInternal( system, group, group->groupFlags | b2_particleGroupNeedsUpdateDepth );
	}

	b2StackFree( &world->stack, localIndices );
	b2StackFree( &world->stack, counts );
	b2StackFree( &world->stack, nexts );
	b2StackFree( &world->stack, lists );
	b2Array_Destroy( contacts );
	b2StackFree( &world->stack, indices );
	system->stamp += 1;
}

// As LiquidFun b2ParticleGroup::DestroyParticles
void b2ParticleGroup_DestroyParticles( b2ParticleGroupId groupId )
{
	B2_ASSERT( b2ParticleGroup_IsValid( groupId ) );
	b2World* world = b2GetWorldLocked( groupId.world0 );
	if ( world == NULL )
	{
		return;
	}

	b2ParticleGroup* group = b2Array_Get( world->particleGroups, groupId.index1 - 1 );
	b2ParticleSystem* system = b2GetGroupSystem( world, group );
	int count = system->count;
	const int* groupIndices = system->buffers.groupIndices;
	for ( int i = 0; i < count; ++i )
	{
		if ( groupIndices[i] == group->id )
		{
			b2SetParticleFlagsInternal( system, i, system->buffers.flags[i] | b2_zombieParticle );
		}
	}
}

// As LiquidFun b2ParticleGroup::GetAllParticleFlags
uint32_t b2ParticleGroup_GetAllParticleFlags( b2ParticleGroupId groupId )
{
	b2ParticleGroup* group = b2GetParticleGroupFromId( groupId );
	b2World* world = b2GetWorld( groupId.world0 );
	b2ParticleSystem* system = b2GetGroupSystem( world, group );
	uint32_t flags = 0;
	int count = system->count;
	const int* groupIndices = system->buffers.groupIndices;
	for ( int i = 0; i < count; ++i )
	{
		if ( groupIndices[i] == group->id )
		{
			flags |= system->buffers.flags[i];
		}
	}
	return flags;
}

// As LiquidFun b2ParticleGroup::GetLinearVelocityFromWorldPoint
b2Vec2 b2ParticleGroup_GetLinearVelocityFromPoint( b2ParticleGroupId groupId, b2Vec2 point )
{
	B2_CHECK_INPUT_RETURN( b2IsValidVec2( point ), b2Vec2_zero );
	b2ParticleGroup* group = b2GetGroupWithStatistics( groupId );
	return b2Add( group->linearVelocity, b2CrossSV( group->angularVelocity, b2Sub( point, group->center ) ) );
}
