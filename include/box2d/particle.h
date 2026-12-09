// SPDX-FileCopyrightText: 2026 Erin Catto
// SPDX-License-Identifier: MIT

#pragma once

#include "base.h"
#include "collision.h"
#include "id.h"
#include "math_types.h"
#include "types.h"

#include <stdbool.h>
#include <stdint.h>

/**
 * @defgroup particle Particles
 * Particle simulation for fluids, soft bodies and powders. This is a re-imagining of Google's
 * LiquidFun for Box2D v3. Each particle system owns a set of equally sized particles that interact
 * with each other and with the shapes of the world.
 *
 * Particle coordinates are single precision and relative to the system origin
 * (b2ParticleSystemDef::origin), which keeps them accurate in large worlds.
 *
 * @warning Particle indices and buffer pointers are invalidated by b2World_Step and by particle
 * creation and destruction, because particles are re-sorted spatially every step. Use the particle
 * user data to track particle identity across steps.
 * @{
 */

/// Particle system id references a particle system instance. This should be treated as an opaque handle.
typedef struct b2ParticleSystemId
{
	int32_t index1;
	uint16_t world0;
	uint16_t generation;
} b2ParticleSystemId;

/// Particle group id references a particle group instance. This should be treated as an opaque handle.
typedef struct b2ParticleGroupId
{
	int32_t index1;
	uint16_t world0;
	uint16_t generation;
} b2ParticleGroupId;

/// Use these to make your identifiers null. You may also use zero initialization to get null.
static const b2ParticleSystemId b2_nullParticleSystemId = B2_NULL_ID;
static const b2ParticleGroupId b2_nullParticleGroupId = B2_NULL_ID;

/// The particle type. Can be combined with the | operator. Values match LiquidFun. LiquidFun's
/// listener and filter flags (bits 9 and 14 to 17) are not supported and the bits are reserved.
typedef enum b2ParticleFlag
{
	/// Water particle.
	b2_waterParticle = 0,

	/// Removed after next simulation step.
	b2_zombieParticle = 1 << 1,

	/// Zero velocity.
	b2_wallParticle = 1 << 2,

	/// With restitution from stretching.
	b2_springParticle = 1 << 3,

	/// With restitution from deformation.
	b2_elasticParticle = 1 << 4,

	/// With viscosity.
	b2_viscousParticle = 1 << 5,

	/// Without isotropic pressure.
	b2_powderParticle = 1 << 6,

	/// With surface tension.
	b2_tensileParticle = 1 << 7,

	/// Mix color between contacting particles.
	b2_colorMixingParticle = 1 << 8,

	/// Prevents other particles from leaking.
	b2_barrierParticle = 1 << 10,

	/// Less compressibility.
	b2_staticPressureParticle = 1 << 11,

	/// Makes pairs or triads with other particles.
	b2_reactiveParticle = 1 << 12,

	/// With high repulsive force.
	b2_repulsiveParticle = 1 << 13,
} b2ParticleFlag;

/// The particle group type. Can be combined with the | operator. Values match LiquidFun.
typedef enum b2ParticleGroupFlag
{
	/// Prevents overlapping or leaking.
	b2_solidParticleGroup = 1 << 0,

	/// Keeps its shape.
	b2_rigidParticleGroup = 1 << 1,

	/// Won't be destroyed if it gets empty.
	b2_particleGroupCanBeEmpty = 1 << 2,
} b2ParticleGroupFlag;

/// Particle color, 8 bits per channel.
typedef struct b2ParticleColor
{
	uint8_t r, g, b, a;
} b2ParticleColor;

/// Particle system definition. Initialize using b2DefaultParticleSystemDef. Tuning values default to
/// the LiquidFun values.
typedef struct b2ParticleSystemDef
{
	/// Particle coordinates are relative to this world position.
	b2Pos origin;

	/// Particle radius. Particles are uniformly sized. Usually meters.
	float radius;

	/// Particle density. Affects the particle mass and the forces exchanged with bodies.
	float density;

	/// Scales the world gravity for particles.
	float gravityScale;

	/// Increases pressure in response to compression. Smaller values allow more compression.
	float pressureStrength;

	/// Reduces velocity along the collision normal. Smaller value reduces less.
	float dampingStrength;

	/// Restores shape of elastic particle groups. Larger values increase elastic particle velocity.
	float elasticStrength;

	/// Restores length of spring particle groups. Larger values increase spring particle velocity.
	float springStrength;

	/// Reduces relative velocity of viscous particles. Larger values slow down viscous particles more.
	float viscousStrength;

	/// Produces pressure on tensile particles. 0~0.2. Larger values increase the amount of surface
	/// tension.
	float surfaceTensionPressureStrength;

	/// Smoothes outline of tensile particles. 0~0.2. Larger values result in rounder, smoother,
	/// water-drop-like clusters of particles.
	float surfaceTensionNormalStrength;

	/// Produces additional pressure on repulsive particles. Larger values repulse more. Negative
	/// values mean attraction. The range where particles behave stably is about -0.2 to 2.0.
	float repulsiveStrength;

	/// Produces repulsion between powder particles. Larger values repulse more.
	float powderStrength;

	/// Pushes particles out of solid particle groups. Larger values repulse more.
	float ejectionStrength;

	/// Produces static pressure. Larger values increase the pressure on neighboring partilces.
	float staticPressureStrength;

	/// Reduces instability in static pressure calculation. Larger values make stabilize static
	/// pressure with fewer iterations.
	float staticPressureRelaxation;

	/// Computes static pressure more precisely. See staticPressureRelaxation.
	int staticPressureIterations;

	/// Determines how fast colors are mixed. 1.0 mixes immediately, 0.5 mixes half way each step.
	float colorMixingStrength;

	/// Granularity of particle lifetimes in seconds.
	float lifetimeGranularity;

	/// Destroy the oldest particle when the system is full.
	bool destroyByAge;

	/// The maximum number of particles. 0 means no maximum.
	int maxCount;

	/// Enable strict particle/body contact checks.
	bool strictContactCheck;

	/// Number of particle iterations per world step. LiquidFun's particleIterations.
	int iterationCount;

	/// Filters particle versus shape interaction. Sensor shapes never interact with particles.
	b2Filter filter;

	/// User data.
	void* userData;

	/// Used internally to detect a valid definition. DO NOT SET.
	int internalValue;
} b2ParticleSystemDef;

/// Particle definition. Initialize using b2DefaultParticleDef.
typedef struct b2ParticleDef
{
	/// Particle flags, see b2ParticleFlag.
	uint32_t flags;

	/// Position relative to the system origin.
	b2Vec2 position;

	/// Linear velocity.
	b2Vec2 velocity;

	/// Particle color. A zero color does not allocate the color buffer.
	b2ParticleColor color;

	/// Lifetime in seconds. A value <= 0 indicates an infinite lifetime.
	float lifetime;

	/// User data, carried through particle re-sorting.
	void* userData;

	/// Optional group to add the particle to.
	b2ParticleGroupId groupId;

	/// Used internally to detect a valid definition. DO NOT SET.
	int internalValue;
} b2ParticleDef;

/// Particle group definition. Initialize using b2DefaultParticleGroupDef.
typedef struct b2ParticleGroupDef
{
	/// Particle flags for all particles in the group, see b2ParticleFlag.
	uint32_t flags;

	/// Group flags, see b2ParticleGroupFlag.
	uint32_t groupFlags;

	/// Group position relative to the system origin. Moves the shape and the explicit positions.
	b2Vec2 position;

	/// Group rotation. Rotates the shape and the explicit positions.
	b2Rot rotation;

	/// The linear velocity of the group origin.
	b2Vec2 linearVelocity;

	/// The angular velocity of the group.
	float angularVelocity;

	/// The color of all particles in the group.
	b2ParticleColor color;

	/// The strength of cohesion among the particles in a group with flag b2_elasticParticle or
	/// b2_springParticle.
	float strength;

	/// Convex region to fill with particles in group local coordinates. A count of zero means none.
	/// One point with a radius is a circle, two points with a radius is a capsule, three or more
	/// points form a convex polygon with an optional radius.
	b2ShapeProxy shape;

	/// The interval of particles in the shape. Zero uses the LiquidFun default of 0.75 times the
	/// particle diameter.
	float stride;

	/// Optional explicit particle positions in group local coordinates.
	const b2Vec2* positions;

	/// Number of explicit positions.
	int positionCount;

	/// Lifetime of the particles in seconds. A value <= 0 indicates an infinite lifetime.
	float lifetime;

	/// User data assigned to the group.
	void* userData;

	/// Optional existing group to add the particles to. The existing group is returned.
	b2ParticleGroupId groupId;

	/// Used internally to detect a valid definition. DO NOT SET.
	int internalValue;
} b2ParticleGroupDef;

/// A contact between two particles. Valid after a world step until the next step or until particles are
/// created or destroyed.
typedef struct b2ParticleContact
{
	/// Particle indices, indexA < indexB.
	int indexA, indexB;

	/// The union of the particle flags.
	uint32_t flags;

	/// Weight of the contact. 1 - distance / diameter.
	float weight;

	/// Unit normal from particle A to particle B. Zero if the particles coincide.
	b2Vec2 normal;
} b2ParticleContact;

/// A contact between a particle and a shape. Valid after a world step until the next step or until
/// particles are created or destroyed.
typedef struct b2ParticleBodyContact
{
	/// The particle index.
	int particleIndex;

	/// The shape touching the particle.
	b2ShapeId shapeId;

	/// Weight of the contact. 1 - distance / diameter.
	float weight;

	/// Unit normal pointing from the particle into the shape.
	b2Vec2 normal;

	/// Effective mass of the contact.
	float mass;
} b2ParticleBodyContact;

/// Use this to initialize your particle system definition.
B2_API b2ParticleSystemDef b2DefaultParticleSystemDef( void );

/// Use this to initialize your particle definition.
B2_API b2ParticleDef b2DefaultParticleDef( void );

/// Use this to initialize your particle group definition.
B2_API b2ParticleGroupDef b2DefaultParticleGroupDef( void );

/// Create a particle system.
B2_API b2ParticleSystemId b2CreateParticleSystem( b2WorldId worldId, const b2ParticleSystemDef* def );

/// Destroy a particle system with all its particles and groups.
B2_API void b2DestroyParticleSystem( b2ParticleSystemId systemId );

/// Particle system id validation.
B2_API bool b2ParticleSystem_IsValid( b2ParticleSystemId systemId );

/// Get the world that owns this particle system.
B2_API b2WorldId b2ParticleSystem_GetWorld( b2ParticleSystemId systemId );

/// Get the system origin. Particle coordinates are relative to this position.
B2_API b2Pos b2ParticleSystem_GetOrigin( b2ParticleSystemId systemId );

/// Pause or resume the simulation of this particle system.
B2_API void b2ParticleSystem_SetPaused( b2ParticleSystemId systemId, bool paused );

/// Is the particle system paused?
B2_API bool b2ParticleSystem_IsPaused( b2ParticleSystemId systemId );

/// Set the particle radius.
B2_API void b2ParticleSystem_SetRadius( b2ParticleSystemId systemId, float radius );

/// Get the particle radius.
B2_API float b2ParticleSystem_GetRadius( b2ParticleSystemId systemId );

/// Set the particle density.
B2_API void b2ParticleSystem_SetDensity( b2ParticleSystemId systemId, float density );

/// Get the particle density.
B2_API float b2ParticleSystem_GetDensity( b2ParticleSystemId systemId );

/// Set the gravity scale.
B2_API void b2ParticleSystem_SetGravityScale( b2ParticleSystemId systemId, float gravityScale );

/// Get the gravity scale.
B2_API float b2ParticleSystem_GetGravityScale( b2ParticleSystemId systemId );

/// Set the pressure strength.
B2_API void b2ParticleSystem_SetPressureStrength( b2ParticleSystemId systemId, float strength );

/// Get the pressure strength.
B2_API float b2ParticleSystem_GetPressureStrength( b2ParticleSystemId systemId );

/// Set the damping strength.
B2_API void b2ParticleSystem_SetDampingStrength( b2ParticleSystemId systemId, float strength );

/// Get the damping strength.
B2_API float b2ParticleSystem_GetDampingStrength( b2ParticleSystemId systemId );

/// Set the number of particle iterations per world step.
B2_API void b2ParticleSystem_SetIterationCount( b2ParticleSystemId systemId, int iterationCount );

/// Get the number of particle iterations per world step.
B2_API int b2ParticleSystem_GetIterationCount( b2ParticleSystemId systemId );

/// Set the maximum particle count. 0 means no maximum.
B2_API void b2ParticleSystem_SetMaxParticleCount( b2ParticleSystemId systemId, int count );

/// Get the maximum particle count. 0 means no maximum.
B2_API int b2ParticleSystem_GetMaxParticleCount( b2ParticleSystemId systemId );

/// Set the filter for particle versus shape interaction.
B2_API void b2ParticleSystem_SetFilter( b2ParticleSystemId systemId, b2Filter filter );

/// Get the filter for particle versus shape interaction.
B2_API b2Filter b2ParticleSystem_GetFilter( b2ParticleSystemId systemId );

/// Set the user data.
B2_API void b2ParticleSystem_SetUserData( b2ParticleSystemId systemId, void* userData );

/// Get the user data.
B2_API void* b2ParticleSystem_GetUserData( b2ParticleSystemId systemId );

/// Create a particle. Returns the particle index or B2_NULL_INDEX if the system is full.
/// The index is valid until the next world step or particle destruction.
B2_API int b2ParticleSystem_CreateParticle( b2ParticleSystemId systemId, const b2ParticleDef* def );

/// Destroy a particle. The particle is flagged as a zombie and removed in the next world step.
B2_API void b2ParticleSystem_DestroyParticle( b2ParticleSystemId systemId, int index );

/// Get the number of particles, including zombies that have not been removed yet.
B2_API int b2ParticleSystem_GetParticleCount( b2ParticleSystemId systemId );

/// Set the flags of a particle, see b2ParticleFlag.
B2_API void b2ParticleSystem_SetParticleFlags( b2ParticleSystemId systemId, int index, uint32_t flags );

/// Get the flags of a particle, see b2ParticleFlag.
B2_API uint32_t b2ParticleSystem_GetParticleFlags( b2ParticleSystemId systemId, int index );

/// Get the group of a particle. Null if the particle has no group.
B2_API b2ParticleGroupId b2ParticleSystem_GetParticleGroup( b2ParticleSystemId systemId, int index );

/// Apply a force to a particle. Ignored for wall particles. Forces are cleared after each step.
B2_API void b2ParticleSystem_ApplyForce( b2ParticleSystemId systemId, int index, b2Vec2 force );

/// Distribute a force over the particles [firstIndex, lastIndex).
B2_API void b2ParticleSystem_ApplyForceRange( b2ParticleSystemId systemId, int firstIndex, int lastIndex,
											  b2Vec2 force );

/// Apply a linear impulse to a particle.
B2_API void b2ParticleSystem_ApplyLinearImpulse( b2ParticleSystemId systemId, int index, b2Vec2 impulse );

/// Distribute a linear impulse over the particles [firstIndex, lastIndex).
B2_API void b2ParticleSystem_ApplyLinearImpulseRange( b2ParticleSystemId systemId, int firstIndex, int lastIndex,
													  b2Vec2 impulse );

/// Get the particle positions, relative to the system origin. Invalidated by a step and by
/// particle creation or destruction.
B2_API b2Vec2* b2ParticleSystem_GetPositions( b2ParticleSystemId systemId );

/// Get the particle velocities. Invalidated by a step and by particle creation or destruction.
B2_API b2Vec2* b2ParticleSystem_GetVelocities( b2ParticleSystemId systemId );

/// Get the particle colors. Allocates the color buffer on first use.
B2_API b2ParticleColor* b2ParticleSystem_GetColors( b2ParticleSystemId systemId );

/// Get the particle flags. Use b2ParticleSystem_SetParticleFlags to modify flags.
B2_API const uint32_t* b2ParticleSystem_GetFlags( b2ParticleSystemId systemId );

/// Get the particle weights computed in the last step (dimensionless density).
B2_API const float* b2ParticleSystem_GetWeights( b2ParticleSystemId systemId );

/// Get the particle user data. Allocates the user data buffer on first use.
B2_API void** b2ParticleSystem_GetParticleUserData( b2ParticleSystemId systemId );

/// Get the particle group indices. Each value is B2_NULL_INDEX or the internal group index, which is
/// b2ParticleGroupId::index1 - 1.
B2_API const int* b2ParticleSystem_GetGroupIndices( b2ParticleSystemId systemId );

/// Get the particle contacts of the last step.
B2_API const b2ParticleContact* b2ParticleSystem_GetContacts( b2ParticleSystemId systemId );

/// Get the number of particle contacts of the last step.
B2_API int b2ParticleSystem_GetContactCount( b2ParticleSystemId systemId );

/// Get the particle versus shape contacts of the last step, sorted by particle index.
B2_API const b2ParticleBodyContact* b2ParticleSystem_GetBodyContacts( b2ParticleSystemId systemId );

/// Get the number of particle versus shape contacts of the last step.
B2_API int b2ParticleSystem_GetBodyContactCount( b2ParticleSystemId systemId );

/// Compute the bounding box of all particles, relative to the system origin, including the particle radius.
B2_API b2AABB b2ParticleSystem_ComputeAABB( b2ParticleSystemId systemId );

/// Create a particle group.
B2_API b2ParticleGroupId b2CreateParticleGroup( b2ParticleSystemId systemId, const b2ParticleGroupDef* def );

/// Destroy a particle group and its particles. The particles are removed in the next world step.
B2_API void b2DestroyParticleGroup( b2ParticleGroupId groupId );

/// Particle group id validation.
B2_API bool b2ParticleGroup_IsValid( b2ParticleGroupId groupId );

/// Get the particle system of a group.
B2_API b2ParticleSystemId b2ParticleGroup_GetParticleSystem( b2ParticleGroupId groupId );

/// Get the number of particles in a group.
B2_API int b2ParticleGroup_GetParticleCount( b2ParticleGroupId groupId );

/// Get the group flags, see b2ParticleGroupFlag.
B2_API uint32_t b2ParticleGroup_GetFlags( b2ParticleGroupId groupId );

/// Set the group flags, see b2ParticleGroupFlag.
B2_API void b2ParticleGroup_SetFlags( b2ParticleGroupId groupId, uint32_t flags );

/// Set the group user data.
B2_API void b2ParticleGroup_SetUserData( b2ParticleGroupId groupId, void* userData );

/// Get the group user data.
B2_API void* b2ParticleGroup_GetUserData( b2ParticleGroupId groupId );

/// Get the total mass of the group.
B2_API float b2ParticleGroup_GetMass( b2ParticleGroupId groupId );

/// Get the rotational inertia of the group about its center of mass.
B2_API float b2ParticleGroup_GetInertia( b2ParticleGroupId groupId );

/// Get the center of mass of the group, relative to the system origin.
B2_API b2Vec2 b2ParticleGroup_GetCenter( b2ParticleGroupId groupId );

/// Get the linear velocity of the group.
B2_API b2Vec2 b2ParticleGroup_GetLinearVelocity( b2ParticleGroupId groupId );

/// Get the angular velocity of the group.
B2_API float b2ParticleGroup_GetAngularVelocity( b2ParticleGroupId groupId );

/// Get the group transform, relative to the system origin. This is the creation transform.
B2_API b2Transform b2ParticleGroup_GetTransform( b2ParticleGroupId groupId );

/// Distribute a force over the particles of the group.
B2_API void b2ParticleGroup_ApplyForce( b2ParticleGroupId groupId, b2Vec2 force );

/// Distribute a linear impulse over the particles of the group.
B2_API void b2ParticleGroup_ApplyLinearImpulse( b2ParticleGroupId groupId, b2Vec2 impulse );

/**@}*/
