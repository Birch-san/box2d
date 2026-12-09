// SPDX-FileCopyrightText: 2026 Erin Catto
// SPDX-License-Identifier: MIT

#include "arena_allocator.h"
#include "core.h"
#include "particle_system.h"
#include "physics_world.h"

#include "box2d/box2d.h"
#include "box2d/collision.h"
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
static bool b2TestPointInProxy( const b2ShapeProxy* proxy, const b2Polygon* polygon, b2Vec2 point )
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

// As LiquidFun CreateParticlesFillShapeForGroup
static void b2FillProxyForGroup( b2World* world, b2ParticleSystem* system, const b2ParticleGroupDef* def,
								 b2Transform transform, int groupIndex )
{
	const b2ShapeProxy* proxy = &def->shape;

	b2Polygon polygon = { 0 };
	if ( proxy->count >= 3 )
	{
		b2Hull hull = b2ComputeHull( proxy->points, proxy->count );
		if ( hull.count == 0 )
		{
			B2_ASSERT( false );
			return;
		}

		polygon = b2MakePolygon( &hull, proxy->radius );
	}

	float stride = def->stride;
	if ( stride == 0.0f )
	{
		stride = b2GetParticleStride( system );
	}

	b2AABB aabb = b2MakeAABB( proxy->points, proxy->count, proxy->radius );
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

	B2_ASSERT( b2ParticleSystem_IsValid( systemId ) );
	b2World* world = b2GetWorldLocked( systemId.world0 );
	if ( world == NULL )
	{
		return b2_nullParticleGroupId;
	}

	b2ParticleSystem* system = b2Array_Get( world->particleSystems, systemId.index1 - 1 );

	int groupIndex;
	if ( B2_IS_NON_NULL( def->groupId ) )
	{
		// Join an existing group. With index set groups this is just membership.
		b2ParticleGroup* group = b2GetParticleGroupFromId( def->groupId );
		B2_ASSERT( group->systemId == system->id );
		groupIndex = group->id;
	}
	else
	{
		groupIndex = b2AllocId( &world->particleGroupIdPool );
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
		group->strength = def->strength;
		group->userData = def->userData;
		group->transform = (b2Transform){ def->position, def->rotation };
		group->stamp = -1;
		b2Array_Push( system->groupIds, groupIndex );
	}

	b2Transform transform = { def->position, def->rotation };
	if ( def->shape.count > 0 )
	{
		b2FillProxyForGroup( world, system, def, transform, groupIndex );
	}

	for ( int i = 0; i < def->positionCount; ++i )
	{
		b2CreateParticleForGroup( world, system, def, transform, def->positions[i], groupIndex );
	}

	b2ParticleGroup* group = b2Array_Get( world->particleGroups, groupIndex );
	b2SetGroupFlagsInternal( system, group, group->groupFlags | def->groupFlags );
	system->stamp += 1;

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
	b2ParticleGroup* group = b2GetParticleGroupFromId( groupId );
	b2World* world = b2GetWorld( groupId.world0 );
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
static void b2UpdateGroupStatistics( b2World* world, b2ParticleSystem* system )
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
