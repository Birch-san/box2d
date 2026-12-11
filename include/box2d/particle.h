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
 * creation and destruction, because particles are re-sorted spatially every step. Use particle
 * handles (b2ParticleSystem_GetParticleHandle) or the particle user data to track particle identity
 * across steps.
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
/// listener and filter flags (bits 9 and 14 to 17) are not supported and the bits are reserved. Gum and
/// adhesive particles are not LiquidFun features.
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

	/// Gum: bonds to touching gum particles. Bonds are springs that creep toward their current length
	/// (plastic), break when overstretched and re-form where gum touches gum, so gum stretches into
	/// strings that thin and snap, stays deformed and fuses with other gum. See b2ParticleSystemDef::gumStrength.
	b2_gumParticle = 1 << 18,

	/// Sticks to the shapes it touches with a bounded force, see b2ParticleSystemDef::adhesionStrength.
	/// Usable alone (mud) or with b2_gumParticle.
	b2_adhesiveParticle = 1 << 19,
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

	/// Stiffness of gum bonds, as springStrength: the fraction of the length error of a bond that is
	/// corrected per particle iteration. 0 to about 0.5.
	float gumStrength;

	/// A gum bond breaks when its length exceeds its rest length times this.
	float gumBreakStretch;

	/// Rate at which the rest length of a gum bond creeps toward its current length, per second. 0 is
	/// elastic, larger values are more plastic (gum stays stretched). The rest length stays between half
	/// a particle diameter and 1.5 diameters.
	float gumPlasticity;

	/// Maximum number of gum bonds per particle, 1 to 16. A particle only gains bonds while it has fewer.
	int gumMaxBonds;

	/// Bond distance in particle diameters, 0 to 1.5. Group creation and join bond gum particles closer
	/// than this (the default covers the diagonals of the fill lattice). During the step gum particles
	/// bond when they touch (closer than one diameter) and are closer than this. The new bond's rest
	/// length is the current distance.
	float gumBondDistance;

	/// Maximum acceleration with which an adhesive particle sticks to a shape it touches, in m/s^2 per
	/// particle (100, about ten times gravity, holds a particle and about nine more hanging from it). Each
	/// contact removes separating and sliding velocity relative to the shape and pulls the particle onto
	/// the surface, up to this bound (fading out over the second particle radius of distance) plus the
	/// contact's own pressure push, so the hold does not depend on the iteration count. A stronger pull
	/// peels the particle off. The reaction goes to the body.
	float adhesionStrength;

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
	/// points form a convex polygon with an optional radius. Two points without a radius are a segment,
	/// which is stroked with particles as a LiquidFun edge shape.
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

/// A connection between two particles, made for spring and barrier particles as LiquidFun, and for gum
/// particles (gum bonds, see b2ParticleSystem_GetGumBonds). Indices are remapped when particles are
/// re-sorted, so they are valid until the next step or particle creation or destruction.
typedef struct b2ParticlePair
{
	/// Particle indices, indexA < indexB.
	int indexA, indexB;

	/// The union of the particle flags.
	uint32_t flags;

	/// The strength of cohesion among the particles.
	float strength;

	/// The initial distance of the particles. The rest length of a gum bond.
	float distance;
} b2ParticlePair;

/// A connection between three particles, made for elastic particles. As LiquidFun. Indices are
/// remapped when particles are re-sorted, so they are valid until the next step or particle creation
/// or destruction.
typedef struct b2ParticleTriad
{
	/// Particle indices, indexA < indexB < indexC.
	int indexA, indexB, indexC;

	/// The union of the particle flags.
	uint32_t flags;

	/// The strength of cohesion among the particles.
	float strength;

	/// Initial positions of the particles relative to their centroid.
	b2Vec2 pa, pb, pc;

	/// Initial values for the angles of the triangle.
	float ka, kb, kc;

	/// Twice the initial signed area of the triangle.
	float s;
} b2ParticleTriad;

/// Prototype for particle overlap queries. Called for each particle found. Return false to terminate
/// the query. The particle index is valid during the callback.
typedef bool b2ParticleQueryFcn( int particleIndex, void* context );

/// Prototype for particle ray casts, as b2CastResultFcn. The point is relative to the system origin.
/// Return -1 to ignore the particle, 0 to terminate, the fraction to clip the ray to this particle or 1
/// to continue without clipping.
typedef float b2ParticleCastResultFcn( int particleIndex, b2Vec2 point, b2Vec2 normal, float fraction, void* context );

/// Use this to initialize your particle system definition.
B2_API b2ParticleSystemDef b2DefaultParticleSystemDef( void );

/// Recommended number of particle iterations for a gravity magnitude, particle radius and time step,
/// as LiquidFun b2CalculateParticleIterations. Between 1 and 8.
B2_API int b2CalculateParticleIterations( float gravity, float radius, float timeStep );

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

/// Set the maximum particle count. 0 means no maximum. The count may not be lowered below the current
/// particle count. As LiquidFun, the maximum is enforced through the buffer capacity: if the buffers
/// were already allocated beyond a newly lowered maximum, particles can still be created until the
/// buffers are full. When the system is full, creation returns B2_NULL_INDEX, or destroys the oldest
/// particle if destruction by age is enabled.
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
/// particle creation or destruction. Use b2ParticleSystem_GetMutablePositions to modify positions.
B2_API const b2Vec2* b2ParticleSystem_GetPositions( b2ParticleSystemId systemId );

/// Get the particle velocities. Invalidated by a step and by particle creation or destruction.
/// Use b2ParticleSystem_GetMutableVelocities to modify velocities.
B2_API const b2Vec2* b2ParticleSystem_GetVelocities( b2ParticleSystemId systemId );

/// Get the particle positions for modification. This invalidates cached group aggregates and the
/// query index, so prefer b2ParticleSystem_GetPositions for reading.
B2_API b2Vec2* b2ParticleSystem_GetMutablePositions( b2ParticleSystemId systemId );

/// Get the particle velocities for modification. This invalidates cached group aggregates.
B2_API b2Vec2* b2ParticleSystem_GetMutableVelocities( b2ParticleSystemId systemId );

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

/// Get the group transform, relative to the system origin. For a rigid group this is updated every
/// step with the motion of the group (as LiquidFun SolveRigid). For other groups it is the transform
/// the group was created with (identity for groups made by a split).
B2_API b2Transform b2ParticleGroup_GetTransform( b2ParticleGroupId groupId );

/// Compute the current orientation of a particle group, also for deformable groups, whose
/// b2ParticleGroup_GetTransform is not maintained. Rigid groups return the rotation of their transform.
/// Otherwise the group needs elastic triads (b2_elasticParticle): the rotation is the best fit of the
/// triads' rest shapes onto the current particle positions (the polar decomposition of their summed
/// moment, as the elastic solver does per triad), composed with the group's creation rotation
/// (b2ParticleGroupDef::rotation). Triads created by b2JoinParticleGroups use the shapes at join time and
/// groups made by b2SplitParticleGroup start from the identity rotation. Costs one pass over the system's
/// triads. Deterministic. Returns false (and leaves rotation unchanged) when the group has no triad.
B2_API bool b2ParticleGroup_ComputeRotation( b2ParticleGroupId groupId, b2Rot* rotation );

/// Distribute a force over the particles of the group.
B2_API void b2ParticleGroup_ApplyForce( b2ParticleGroupId groupId, b2Vec2 force );

/// Distribute a linear impulse over the particles of the group.
B2_API void b2ParticleGroup_ApplyLinearImpulse( b2ParticleGroupId groupId, b2Vec2 impulse );

/// Set the elastic strength.
B2_API void b2ParticleSystem_SetElasticStrength( b2ParticleSystemId systemId, float strength );

/// Get the elastic strength.
B2_API float b2ParticleSystem_GetElasticStrength( b2ParticleSystemId systemId );

/// Set the spring strength.
B2_API void b2ParticleSystem_SetSpringStrength( b2ParticleSystemId systemId, float strength );

/// Get the spring strength.
B2_API float b2ParticleSystem_GetSpringStrength( b2ParticleSystemId systemId );

/// Set the viscous strength.
B2_API void b2ParticleSystem_SetViscousStrength( b2ParticleSystemId systemId, float strength );

/// Get the viscous strength.
B2_API float b2ParticleSystem_GetViscousStrength( b2ParticleSystemId systemId );

/// Set the surface tension pressure strength.
B2_API void b2ParticleSystem_SetSurfaceTensionPressureStrength( b2ParticleSystemId systemId, float strength );

/// Get the surface tension pressure strength.
B2_API float b2ParticleSystem_GetSurfaceTensionPressureStrength( b2ParticleSystemId systemId );

/// Set the surface tension normal strength.
B2_API void b2ParticleSystem_SetSurfaceTensionNormalStrength( b2ParticleSystemId systemId, float strength );

/// Get the surface tension normal strength.
B2_API float b2ParticleSystem_GetSurfaceTensionNormalStrength( b2ParticleSystemId systemId );

/// Set the repulsive strength.
B2_API void b2ParticleSystem_SetRepulsiveStrength( b2ParticleSystemId systemId, float strength );

/// Get the repulsive strength.
B2_API float b2ParticleSystem_GetRepulsiveStrength( b2ParticleSystemId systemId );

/// Set the powder strength.
B2_API void b2ParticleSystem_SetPowderStrength( b2ParticleSystemId systemId, float strength );

/// Get the powder strength.
B2_API float b2ParticleSystem_GetPowderStrength( b2ParticleSystemId systemId );

/// Set the ejection strength.
B2_API void b2ParticleSystem_SetEjectionStrength( b2ParticleSystemId systemId, float strength );

/// Get the ejection strength.
B2_API float b2ParticleSystem_GetEjectionStrength( b2ParticleSystemId systemId );

/// Set the static pressure strength.
B2_API void b2ParticleSystem_SetStaticPressureStrength( b2ParticleSystemId systemId, float strength );

/// Get the static pressure strength.
B2_API float b2ParticleSystem_GetStaticPressureStrength( b2ParticleSystemId systemId );

/// Set the static pressure relaxation.
B2_API void b2ParticleSystem_SetStaticPressureRelaxation( b2ParticleSystemId systemId, float relaxation );

/// Get the static pressure relaxation.
B2_API float b2ParticleSystem_GetStaticPressureRelaxation( b2ParticleSystemId systemId );

/// Set the number of static pressure iterations.
B2_API void b2ParticleSystem_SetStaticPressureIterations( b2ParticleSystemId systemId, int iterations );

/// Get the number of static pressure iterations.
B2_API int b2ParticleSystem_GetStaticPressureIterations( b2ParticleSystemId systemId );

/// Set the color mixing strength.
B2_API void b2ParticleSystem_SetColorMixingStrength( b2ParticleSystemId systemId, float strength );

/// Get the color mixing strength.
B2_API float b2ParticleSystem_GetColorMixingStrength( b2ParticleSystemId systemId );

/// Enable or disable strict particle versus shape contact checks.
B2_API void b2ParticleSystem_SetStrictContactCheck( b2ParticleSystemId systemId, bool enabled );

/// Are strict particle versus shape contact checks enabled?
B2_API bool b2ParticleSystem_GetStrictContactCheck( b2ParticleSystemId systemId );

/// Destroy the oldest particle when a particle is created in a full system.
B2_API void b2ParticleSystem_SetDestructionByAge( b2ParticleSystemId systemId, bool enabled );

/// Is destruction by age enabled?
B2_API bool b2ParticleSystem_GetDestructionByAge( b2ParticleSystemId systemId );

/// Get the union of all particle flags. This may include flags of particles that were changed or
/// destroyed since the last step.
B2_API uint32_t b2ParticleSystem_GetAllParticleFlags( b2ParticleSystemId systemId );

/// Get the union of all group flags. This may include flags of groups that were changed or destroyed
/// since the last step.
B2_API uint32_t b2ParticleSystem_GetAllGroupFlags( b2ParticleSystemId systemId );

/// Get the position of a particle, relative to the system origin.
B2_API b2Vec2 b2ParticleSystem_GetParticlePosition( b2ParticleSystemId systemId, int index );

/// Set the position of a particle, relative to the system origin.
B2_API void b2ParticleSystem_SetParticlePosition( b2ParticleSystemId systemId, int index, b2Vec2 position );

/// Get the velocity of a particle.
B2_API b2Vec2 b2ParticleSystem_GetParticleVelocity( b2ParticleSystemId systemId, int index );

/// Set the velocity of a particle.
B2_API void b2ParticleSystem_SetParticleVelocity( b2ParticleSystemId systemId, int index, b2Vec2 velocity );

/// Set the lifetime of a particle in seconds, relative to the current time. A value <= 0 makes the
/// lifetime infinite.
B2_API void b2ParticleSystem_SetParticleLifetime( b2ParticleSystemId systemId, int index, float lifetime );

/// Get the remaining lifetime of a particle in seconds. A value <= 0 means the lifetime is infinite.
B2_API float b2ParticleSystem_GetParticleLifetime( b2ParticleSystemId systemId, int index );

/// Get the expiration times of the particles, in units of the lifetime granularity. Positive values
/// are the times at which the particles expire, values <= 0 indicate an infinite lifetime (more negative
/// values are newer particles). Enables lifetime tracking. Invalidated like the other buffers.
B2_API const int* b2ParticleSystem_GetExpirationTimes( b2ParticleSystemId systemId );

/// Get the particle indices sorted by expiration time, as LiquidFun GetIndexByExpirationTimeBuffer:
/// particles with an infinite lifetime first (oldest first), then particles with a finite lifetime
/// (latest expiration first). Enables lifetime tracking. Invalidated like the other buffers.
B2_API const int* b2ParticleSystem_GetIndicesByExpirationTime( b2ParticleSystemId systemId );

/// Convert an expiration time to a lifetime in seconds relative to the current time.
B2_API float b2ParticleSystem_ExpirationTimeToLifetime( b2ParticleSystemId systemId, int expirationTime );

/// Destroy the oldest particle, preferring particles with a finite lifetime. The index 0 destroys the
/// oldest, 1 the second oldest, and so on. As LiquidFun DestroyOldestParticle.
B2_API void b2ParticleSystem_DestroyOldestParticle( b2ParticleSystemId systemId, int index );

/// Destroy the particles whose centers are inside a shape. The shape is relative to the system origin.
/// Returns the number of particles destroyed. The particles are removed in the next step.
B2_API int b2ParticleSystem_DestroyParticlesInShape( b2ParticleSystemId systemId, const b2ShapeProxy* shape,
													 b2Transform transform );

/// Get a handle for a particle, which stays valid when particles are re-sorted. The handle is
/// allocated on first use. Use b2ParticleSystem_GetParticleIndex to find the current particle index.
B2_API int b2ParticleSystem_GetParticleHandle( b2ParticleSystemId systemId, int index );

/// Get the current index of the particle referenced by a handle. Returns B2_NULL_INDEX if the
/// particle was destroyed.
B2_API int b2ParticleSystem_GetParticleIndex( b2ParticleSystemId systemId, int handle );

/// Release a handle. Handles are not reused until they are released, even if the particle was destroyed.
B2_API void b2ParticleSystem_ReleaseParticleHandle( b2ParticleSystemId systemId, int handle );

/// Query the particles with centers inside a box relative to the system origin.
B2_API void b2ParticleSystem_OverlapAABB( b2ParticleSystemId systemId, b2AABB aabb, b2ParticleQueryFcn* fcn,
										  void* context );

/// Query the particles with centers inside a shape. The shape is relative to the system origin. Add the
/// particle radius to the shape radius to find the particles that touch the shape.
B2_API void b2ParticleSystem_OverlapShape( b2ParticleSystemId systemId, const b2ShapeProxy* shape,
										   b2Transform transform, b2ParticleQueryFcn* fcn, void* context );

/// Cast a ray against the particles, as LiquidFun RayCast. The origin is relative to the system
/// origin. As LiquidFun, the particles are hit as discs with a radius of one particle diameter.
B2_API void b2ParticleSystem_CastRay( b2ParticleSystemId systemId, b2Vec2 origin, b2Vec2 translation,
									  b2ParticleCastResultFcn* fcn, void* context );

/// Compute the kinetic energy that can be lost by damping force, as LiquidFun.
B2_API float b2ParticleSystem_ComputeCollisionEnergy( b2ParticleSystemId systemId );

/// Get the pairs of spring and barrier particles.
B2_API const b2ParticlePair* b2ParticleSystem_GetPairs( b2ParticleSystemId systemId );

/// Get the number of pairs.
B2_API int b2ParticleSystem_GetPairCount( b2ParticleSystemId systemId );

/// Get the triads of elastic particles.
B2_API const b2ParticleTriad* b2ParticleSystem_GetTriads( b2ParticleSystemId systemId );

/// Get the number of triads.
B2_API int b2ParticleSystem_GetTriadCount( b2ParticleSystemId systemId );

/// Get the gum bonds. A bond is a pair whose distance is its current rest length. Indices are remapped
/// like the pairs and the order is deterministic. Useful to draw gum strings.
B2_API const b2ParticlePair* b2ParticleSystem_GetGumBonds( b2ParticleSystemId systemId );

/// Get the number of gum bonds.
B2_API int b2ParticleSystem_GetGumBondCount( b2ParticleSystemId systemId );

/// Set the gum bond stiffness, see b2ParticleSystemDef::gumStrength.
B2_API void b2ParticleSystem_SetGumStrength( b2ParticleSystemId systemId, float strength );

/// Get the gum bond stiffness.
B2_API float b2ParticleSystem_GetGumStrength( b2ParticleSystemId systemId );

/// Set the stretch at which gum bonds break, see b2ParticleSystemDef::gumBreakStretch.
B2_API void b2ParticleSystem_SetGumBreakStretch( b2ParticleSystemId systemId, float stretch );

/// Get the stretch at which gum bonds break.
B2_API float b2ParticleSystem_GetGumBreakStretch( b2ParticleSystemId systemId );

/// Set the gum plasticity, see b2ParticleSystemDef::gumPlasticity.
B2_API void b2ParticleSystem_SetGumPlasticity( b2ParticleSystemId systemId, float plasticity );

/// Get the gum plasticity.
B2_API float b2ParticleSystem_GetGumPlasticity( b2ParticleSystemId systemId );

/// Set the maximum number of gum bonds per particle, see b2ParticleSystemDef::gumMaxBonds.
B2_API void b2ParticleSystem_SetGumMaxBonds( b2ParticleSystemId systemId, int count );

/// Get the maximum number of gum bonds per particle.
B2_API int b2ParticleSystem_GetGumMaxBonds( b2ParticleSystemId systemId );

/// Set the gum bond distance in particle diameters, see b2ParticleSystemDef::gumBondDistance.
B2_API void b2ParticleSystem_SetGumBondDistance( b2ParticleSystemId systemId, float distance );

/// Get the gum bond distance in particle diameters.
B2_API float b2ParticleSystem_GetGumBondDistance( b2ParticleSystemId systemId );

/// Set the adhesion strength, see b2ParticleSystemDef::adhesionStrength.
B2_API void b2ParticleSystem_SetAdhesionStrength( b2ParticleSystemId systemId, float strength );

/// Get the adhesion strength.
B2_API float b2ParticleSystem_GetAdhesionStrength( b2ParticleSystemId systemId );

/// Get the number of particle groups.
B2_API int b2ParticleSystem_GetParticleGroupCount( b2ParticleSystemId systemId );

/// Get the particle groups. Returns the number of group ids written, at most capacity.
B2_API int b2ParticleSystem_GetParticleGroups( b2ParticleSystemId systemId, b2ParticleGroupId* groupIds, int capacity );

/// Join two groups. The particles of groupB move to groupA and pairs and triads are created between the
/// two groups as LiquidFun. groupB is destroyed.
B2_API void b2JoinParticleGroups( b2ParticleGroupId groupIdA, b2ParticleGroupId groupIdB );

/// Split a group into its connected components, as LiquidFun SplitParticleGroup. The largest component
/// stays in the group, the others move to new groups with the same flags and user data.
B2_API void b2SplitParticleGroup( b2ParticleGroupId groupId );

/// Destroy the particles of a group. The group is destroyed with its last particle unless it has the
/// flag b2_particleGroupCanBeEmpty. The particles are removed in the next step.
B2_API void b2ParticleGroup_DestroyParticles( b2ParticleGroupId groupId );

/// Get the union of the particle flags of the group.
B2_API uint32_t b2ParticleGroup_GetAllParticleFlags( b2ParticleGroupId groupId );

/// Get the velocity of the group at a point relative to the system origin.
B2_API b2Vec2 b2ParticleGroup_GetLinearVelocityFromPoint( b2ParticleGroupId groupId, b2Vec2 point );

/**@}*/
