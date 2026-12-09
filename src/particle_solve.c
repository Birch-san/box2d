// SPDX-FileCopyrightText: 2026 Erin Catto
// SPDX-License-Identifier: MIT

#include "arena_allocator.h"
#include "body.h"
#include "core.h"
#include "particle_system.h"
#include "physics_world.h"
#include "shape.h"
#include "solver_set.h"

#include "box2d/constants.h"
#include "box2d/math_functions.h"

#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

// Particle solver stages. Each stage copies the maths of the LiquidFun pass named in its comment.
//
// Per strip stages write only to the particles of their strips. Colored stages run on even strips,
// then on odd strips, and scatter to both particles of a contact. Stages never write to bodies:
// impulses on bodies are stored per body contact (or per strip for collisions) and applied by a
// serial stage in a fixed order. Within a stage, body velocities are those at the start of the stage.

static float b2GetCriticalVelocity( const b2ParticleSystem* system, const b2ParticleStepContext* context )
{
	return system->diameter * context->inv_dt;
}

static float b2GetCriticalPressure( const b2ParticleSystem* system, const b2ParticleStepContext* context )
{
	float criticalVelocity = b2GetCriticalVelocity( system, context );
	return system->def.density * criticalVelocity * criticalVelocity;
}

// Same maths as the static b2LimitVelocity in body.c, used by b2Body_ApplyLinearImpulse
static void b2LimitBodyVelocity( b2BodyState* state, float maxLinearSpeed )
{
	float v2 = b2LengthSquared( state->linearVelocity );
	if ( v2 > maxLinearSpeed * maxLinearSpeed )
	{
		state->linearVelocity = b2MulSV( maxLinearSpeed / sqrtf( v2 ), state->linearVelocity );
	}
}

// Same maths as b2Body_ApplyLinearImpulse. The point and center are relative to the system origin.
// Serial stages only: the velocity before the particle phase is recorded for the collision stage.
static void b2ApplyParticleImpulseToBody( b2World* world, int bodyId, b2BodyState* state, float invMass,
										  float invInertia, b2Vec2 center, b2Vec2 point, b2Vec2 impulse,
										  float maxLinearSpeed )
{
	b2RecordParticleBodyVelocity( world, bodyId, state );
	state->linearVelocity = b2MulAdd( state->linearVelocity, invMass, impulse );
	state->angularVelocity += invInertia * b2Cross( b2Sub( point, center ), impulse );
	b2LimitBodyVelocity( state, maxLinearSpeed );
}

// As LiquidFun ComputeWeight, body contact part. Also clears the weights of the strip.
void b2ParticleWeightsBodyStage( b2ParticleSystem* system, b2ParticleStepContext* context, int stripStart, int stripEnd,
								 int workerIndex )
{
	B2_UNUSED( context, workerIndex );

	float* weights = system->weights;
	const b2ParticleBodyContact* bodyContacts = system->bodyContacts.data;

	for ( int s = stripStart; s < stripEnd; ++s )
	{
		const b2ParticleStrip* strip = system->strips.data + s;
		for ( int i = strip->start; i < strip->end; ++i )
		{
			weights[i] = 0.0f;
		}

		for ( int k = strip->bodyContactStart; k < strip->bodyContactEnd; ++k )
		{
			const b2ParticleBodyContact* contact = bodyContacts + k;
			weights[contact->particleIndex] += contact->weight;
		}
	}
}

// As LiquidFun ComputeWeight, particle contact part. Colored.
void b2ParticleWeightsStage( b2ParticleSystem* system, b2ParticleStepContext* context, int stripStart, int stripEnd,
							 int workerIndex )
{
	B2_UNUSED( context, workerIndex );

	float* weights = system->weights;
	const b2ParticleContact* contacts = system->contacts.data;

	for ( int s = stripStart; s < stripEnd; ++s )
	{
		const b2ParticleStrip* strip = system->strips.data + s;
		for ( int k = strip->contactStart; k < strip->contactEnd; ++k )
		{
			const b2ParticleContact* contact = contacts + k;
			float w = contact->weight;
			weights[contact->indexA] += w;
			weights[contact->indexB] += w;
		}
	}
}

// As LiquidFun SolveForce. Forces are applied every iteration with the sub-step and cleared after the
// last iteration.
void b2ParticleForceStage( b2ParticleSystem* system, b2ParticleStepContext* context, int stripStart, int stripEnd,
						   int workerIndex )
{
	B2_UNUSED( workerIndex );

	float velocityPerForce = context->dt * b2GetParticleInvMass( system );
	b2Vec2* velocities = system->buffers.velocities;
	const b2Vec2* forces = system->buffers.forces;

	for ( int s = stripStart; s < stripEnd; ++s )
	{
		const b2ParticleStrip* strip = system->strips.data + s;
		for ( int i = strip->start; i < strip->end; ++i )
		{
			velocities[i] = b2MulAdd( velocities[i], velocityPerForce, forces[i] );
		}
	}
}

// As LiquidFun SolveGravity
void b2ParticleGravityStage( b2ParticleSystem* system, b2ParticleStepContext* context, int stripStart, int stripEnd,
							 int workerIndex )
{
	B2_UNUSED( workerIndex );

	b2Vec2 gravity = b2MulSV( context->dt * system->def.gravityScale, context->world->gravity );
	b2Vec2* velocities = system->buffers.velocities;

	for ( int s = stripStart; s < stripEnd; ++s )
	{
		const b2ParticleStrip* strip = system->strips.data + s;
		for ( int i = strip->start; i < strip->end; ++i )
		{
			velocities[i] = b2Add( velocities[i], gravity );
		}
	}
}

// As LiquidFun SolvePressure, pressure per particle as a linear function of density
void b2ParticlePressureAccumulateStage( b2ParticleSystem* system, b2ParticleStepContext* context, int stripStart,
										int stripEnd, int workerIndex )
{
	B2_UNUSED( workerIndex );

	float criticalPressure = b2GetCriticalPressure( system, context );
	float pressurePerWeight = system->def.pressureStrength * criticalPressure;
	float maxPressure = B2_MAX_PARTICLE_PRESSURE * criticalPressure;
	const float* weights = system->weights;
	float* accumulations = system->accumulations;
	const uint32_t* flags = system->buffers.flags;
	bool noPressure = ( system->allParticleFlags & B2_PARTICLE_NO_PRESSURE_FLAGS ) != 0;

	for ( int s = stripStart; s < stripEnd; ++s )
	{
		const b2ParticleStrip* strip = system->strips.data + s;
		for ( int i = strip->start; i < strip->end; ++i )
		{
			float w = weights[i];
			float h = pressurePerWeight * b2MaxFloat( 0.0f, w - B2_MIN_PARTICLE_WEIGHT );
			accumulations[i] = b2MinFloat( h, maxPressure );
		}

		// ignores particles which have their own repulsive force
		if ( noPressure )
		{
			for ( int i = strip->start; i < strip->end; ++i )
			{
				if ( flags[i] & B2_PARTICLE_NO_PRESSURE_FLAGS )
				{
					accumulations[i] = 0.0f;
				}
			}
		}

		// static pressure
		if ( system->allParticleFlags & b2_staticPressureParticle )
		{
			const float* staticPressures = system->buffers.staticPressures;
			for ( int i = strip->start; i < strip->end; ++i )
			{
				if ( flags[i] & b2_staticPressureParticle )
				{
					accumulations[i] += staticPressures[i];
				}
			}
		}
	}
}

// As LiquidFun SolvePressure, body contact part. The body impulse is deferred.
void b2ParticlePressureBodyStage( b2ParticleSystem* system, b2ParticleStepContext* context, int stripStart,
								  int stripEnd, int workerIndex )
{
	B2_UNUSED( workerIndex );

	float criticalPressure = b2GetCriticalPressure( system, context );
	float pressurePerWeight = system->def.pressureStrength * criticalPressure;
	float velocityPerPressure = context->dt / ( system->def.density * system->diameter );
	float invMass = b2GetParticleInvMass( system );
	const float* accumulations = system->accumulations;
	b2Vec2* velocities = system->buffers.velocities;
	const b2ParticleBodyContact* bodyContacts = system->bodyContacts.data;
	b2Vec2* impulses = system->bodyContactImpulses.data;

	for ( int s = stripStart; s < stripEnd; ++s )
	{
		const b2ParticleStrip* strip = system->strips.data + s;
		for ( int k = strip->bodyContactStart; k < strip->bodyContactEnd; ++k )
		{
			const b2ParticleBodyContact* contact = bodyContacts + k;
			int a = contact->particleIndex;
			float w = contact->weight;
			float m = contact->mass;
			b2Vec2 n = contact->normal;
			float h = accumulations[a] + pressurePerWeight * w;
			b2Vec2 f = b2MulSV( velocityPerPressure * w * m * h, n );
			velocities[a] = b2MulSub( velocities[a], invMass, f );
			impulses[k] = f;
		}
	}
}

// As LiquidFun SolvePressure, particle contact part. Colored.
void b2ParticlePressureStage( b2ParticleSystem* system, b2ParticleStepContext* context, int stripStart, int stripEnd,
							  int workerIndex )
{
	B2_UNUSED( workerIndex );

	float velocityPerPressure = context->dt / ( system->def.density * system->diameter );
	const float* accumulations = system->accumulations;
	b2Vec2* velocities = system->buffers.velocities;
	const b2ParticleContact* contacts = system->contacts.data;

	for ( int s = stripStart; s < stripEnd; ++s )
	{
		const b2ParticleStrip* strip = system->strips.data + s;
		for ( int k = strip->contactStart; k < strip->contactEnd; ++k )
		{
			const b2ParticleContact* contact = contacts + k;
			int a = contact->indexA;
			int b = contact->indexB;
			float w = contact->weight;
			b2Vec2 n = contact->normal;
			float h = accumulations[a] + accumulations[b];
			b2Vec2 f = b2MulSV( velocityPerPressure * w * h, n );
			velocities[a] = b2Sub( velocities[a], f );
			velocities[b] = b2Add( velocities[b], f );
		}
	}
}

// As LiquidFun SolveDamping, body contact part. The body impulse is deferred.
void b2ParticleDampingBodyStage( b2ParticleSystem* system, b2ParticleStepContext* context, int stripStart, int stripEnd,
								 int workerIndex )
{
	B2_UNUSED( workerIndex );

	float linearDamping = system->def.dampingStrength;
	float quadraticDamping = 1.0f / b2GetCriticalVelocity( system, context );
	float invMass = b2GetParticleInvMass( system );
	const b2Vec2* positions = system->buffers.positions;
	b2Vec2* velocities = system->buffers.velocities;
	const b2ParticleBodyContact* bodyContacts = system->bodyContacts.data;
	const int* bodyContactRefs = system->bodyContactRefs.data;
	const b2ParticleBodyRef* bodyRefs = system->bodyRefs.data;
	b2Vec2* impulses = system->bodyContactImpulses.data;

	for ( int s = stripStart; s < stripEnd; ++s )
	{
		const b2ParticleStrip* strip = system->strips.data + s;
		for ( int k = strip->bodyContactStart; k < strip->bodyContactEnd; ++k )
		{
			const b2ParticleBodyContact* contact = bodyContacts + k;
			const b2ParticleBodyRef* ref = bodyRefs + bodyContactRefs[k];
			int a = contact->particleIndex;
			float w = contact->weight;
			float m = contact->mass;
			b2Vec2 n = contact->normal;
			b2Vec2 p = positions[a];

			// body velocity at p
			b2Vec2 bodyVelocity = b2Vec2_zero;
			if ( ref->state != NULL )
			{
				bodyVelocity = b2Add( ref->state->linearVelocity,
									  b2CrossSV( ref->state->angularVelocity, b2Sub( p, ref->center ) ) );
			}

			b2Vec2 v = b2Sub( bodyVelocity, velocities[a] );
			float vn = b2Dot( v, n );
			if ( vn < 0.0f )
			{
				float damping = b2MaxFloat( linearDamping * w, b2MinFloat( -quadraticDamping * vn, 0.5f ) );
				b2Vec2 f = b2MulSV( damping * m * vn, n );
				velocities[a] = b2MulAdd( velocities[a], invMass, f );
				impulses[k] = b2Neg( f );
			}
			else
			{
				impulses[k] = b2Vec2_zero;
			}
		}
	}
}

// As LiquidFun SolveDamping, particle contact part. Colored, Gauss-Seidel in strip order.
void b2ParticleDampingStage( b2ParticleSystem* system, b2ParticleStepContext* context, int stripStart, int stripEnd,
							 int workerIndex )
{
	B2_UNUSED( workerIndex );

	float linearDamping = system->def.dampingStrength;
	float quadraticDamping = 1.0f / b2GetCriticalVelocity( system, context );
	b2Vec2* velocities = system->buffers.velocities;
	const b2ParticleContact* contacts = system->contacts.data;

	for ( int s = stripStart; s < stripEnd; ++s )
	{
		const b2ParticleStrip* strip = system->strips.data + s;
		for ( int k = strip->contactStart; k < strip->contactEnd; ++k )
		{
			const b2ParticleContact* contact = contacts + k;
			int a = contact->indexA;
			int b = contact->indexB;
			float w = contact->weight;
			b2Vec2 n = contact->normal;
			b2Vec2 v = b2Sub( velocities[b], velocities[a] );
			float vn = b2Dot( v, n );
			if ( vn < 0.0f )
			{
				float damping = b2MaxFloat( linearDamping * w, b2MinFloat( -quadraticDamping * vn, 0.5f ) );
				b2Vec2 f = b2MulSV( damping * vn, n );
				velocities[a] = b2Add( velocities[a], f );
				velocities[b] = b2Sub( velocities[b], f );
			}
		}
	}
}

// Serial: apply the deferred body contact impulses in contact order, as LiquidFun ApplyLinearImpulse
// on the body. Touched bodies were woken when the body contacts were merged.
void b2ParticleApplyBodyImpulsesStage( b2ParticleSystem* system, b2ParticleStepContext* context, int stripStart,
									   int stripEnd, int workerIndex )
{
	B2_UNUSED( stripStart, stripEnd, workerIndex );

	float maxLinearSpeed = context->world->maxLinearSpeed;
	const b2Vec2* positions = system->buffers.positions;
	const b2ParticleBodyContact* bodyContacts = system->bodyContacts.data;
	const int* bodyContactRefs = system->bodyContactRefs.data;
	const b2ParticleBodyRef* bodyRefs = system->bodyRefs.data;
	b2Vec2* impulses = system->bodyContactImpulses.data;
	int bodyContactCount = system->bodyContacts.count;

	for ( int k = 0; k < bodyContactCount; ++k )
	{
		b2Vec2 f = impulses[k];
		if ( f.x == 0.0f && f.y == 0.0f )
		{
			continue;
		}

		impulses[k] = b2Vec2_zero;

		const b2ParticleBodyRef* ref = bodyRefs + bodyContactRefs[k];
		if ( ref->isDynamic == false || ref->state == NULL )
		{
			continue;
		}

		b2Vec2 p = positions[bodyContacts[k].particleIndex];
		b2ApplyParticleImpulseToBody( context->world, ref->bodyId, ref->state, ref->invMass, ref->invInertia, ref->center, p,
									  f, maxLinearSpeed );
	}
}

// As LiquidFun LimitVelocity
void b2ParticleLimitVelocityStage( b2ParticleSystem* system, b2ParticleStepContext* context, int stripStart,
								   int stripEnd, int workerIndex )
{
	B2_UNUSED( workerIndex );

	float criticalVelocity = b2GetCriticalVelocity( system, context );
	float criticalVelocitySquared = criticalVelocity * criticalVelocity;
	b2Vec2* velocities = system->buffers.velocities;

	for ( int s = stripStart; s < stripEnd; ++s )
	{
		const b2ParticleStrip* strip = system->strips.data + s;
		for ( int i = strip->start; i < strip->end; ++i )
		{
			b2Vec2 v = velocities[i];
			float v2 = b2Dot( v, v );
			if ( v2 > criticalVelocitySquared )
			{
				velocities[i] = b2MulSV( sqrtf( criticalVelocitySquared / v2 ), v );
			}
		}
	}
}

// Advance the candidates of a strip by time t along their predicted motion: the pose, center and
// bounds at t of a body moving with the candidate velocity (the velocity before the particle phase).
static void b2AdvanceParticleCandidates( b2World* world, b2ParticleStripOutput* output, float t )
{
	b2ParticleShapeCandidate* candidates = output->candidates.data;
	for ( int c = 0; c < output->candidates.count; ++c )
	{
		b2ParticleShapeCandidate* candidate = candidates + c;
		b2Vec2 v = candidate->linearVelocity;
		float w = candidate->angularVelocity;
		if ( v.x == 0.0f && v.y == 0.0f && w == 0.0f )
		{
			continue;
		}

		b2Rot q0 = candidate->transform.q;
		b2Vec2 localCenter = b2InvRotateVector( q0, b2Sub( candidate->center, candidate->transform.p ) );
		candidate->center = b2MulAdd( candidate->center, t, v );
		candidate->transform.q = b2IntegrateRotation( q0, t * w );
		candidate->transform.p = b2Sub( candidate->center, b2RotateVector( candidate->transform.q, localCenter ) );

		const b2Shape* shape = world->shapes.data + candidate->shapeId;
		b2WorldTransform transform = { { candidate->transform.p.x, candidate->transform.p.y }, candidate->transform.q };
		candidate->box = b2ComputeShapeAABB( shape, transform );
	}
}

// As LiquidFun SolveCollision, with the displacement relative to the body instead of LiquidFun's
// previous body transform. The particle is ray cast against the shape in the body frame using
// dt * (v_particle - v_body(p)). On a hit the end position is the hit point carried along with the
// body plus a slop along the normal. The momentum lost by the particle is given to the body (deferred).
//
// The body motion is predicted from the body velocity before the particle phase of this step (see
// b2ParticleCandidateCallback). Bodies do not move between particle iterations, but particles hit in
// an iteration are carried along with the predicted motion, so iteration k collides against the pose
// predicted at k * dt. A particle that starts the iteration slightly inside a shape (the body moved a
// little differently than predicted, LiquidFun's ray casts ignore it) is pushed out along the shape
// normal to the slop distance, if it is less than a particle radius deep.
void b2ParticleCollisionStage( b2ParticleSystem* system, b2ParticleStepContext* context, int stripStart, int stripEnd,
							   int workerIndex )
{
	B2_UNUSED( workerIndex );

	b2World* world = context->world;
	float dt = context->dt;
	float inv_dt = context->inv_dt;
	float particleMass = b2GetParticleMass( system );
	const b2Vec2* positions = system->buffers.positions;
	b2Vec2* velocities = system->buffers.velocities;
	const uint32_t* flags = system->buffers.flags;
	float slop = B2_LINEAR_SLOP;
	float maxPushOut = 0.5f * system->diameter;

	for ( int s = stripStart; s < stripEnd; ++s )
	{
		const b2ParticleStrip* strip = system->strips.data + s;
		b2ParticleStripOutput* output = system->stripOutputs.data + s;
		b2Array_Clear( output->impulses );

		// Swept strip bounds
		b2AABB box = { positions[strip->start], positions[strip->start] };
		for ( int a = strip->start; a < strip->end; ++a )
		{
			b2Vec2 p1 = positions[a];
			b2Vec2 p2 = b2MulAdd( p1, dt, velocities[a] );
			box.lowerBound = b2Min( box.lowerBound, b2Min( p1, p2 ) );
			box.upperBound = b2Max( box.upperBound, b2Max( p1, p2 ) );
		}

		b2Vec2 margin = { slop, slop };
		box.lowerBound = b2Sub( box.lowerBound, margin );
		box.upperBound = b2Add( box.upperBound, margin );

		b2QueryParticleCandidates( world, system, output, box, context->movingBodyMargin );

		int candidateCount = output->candidates.count;
		if ( candidateCount == 0 )
		{
			continue;
		}

		if ( context->iteration > 0 )
		{
			b2AdvanceParticleCandidates( world, output, (float)context->iteration * dt );
		}

		const b2ParticleShapeCandidate* candidates = output->candidates.data;
		for ( int a = strip->start; a < strip->end; ++a )
		{
			b2Vec2 p = positions[a];
			b2Vec2 v = velocities[a];

			for ( int c = 0; c < candidateCount; ++c )
			{
				const b2ParticleShapeCandidate* candidate = candidates + c;
				b2Vec2 bodyVelocity = b2Add( candidate->linearVelocity,
											 b2CrossSV( candidate->angularVelocity, b2Sub( p, candidate->center ) ) );
				b2Vec2 translation = b2MulSV( dt, b2Sub( v, bodyVelocity ) );
				if ( translation.x == 0.0f && translation.y == 0.0f )
				{
					continue;
				}

				// Reject using the bounds of the relative ray
				b2Vec2 end = b2Add( p, translation );
				b2Vec2 lower = b2Min( p, end );
				b2Vec2 upper = b2Max( p, end );
				b2AABB cb = candidate->box;
				if ( upper.x < cb.lowerBound.x - slop || cb.upperBound.x + slop < lower.x ||
					 upper.y < cb.lowerBound.y - slop || cb.upperBound.y + slop < lower.y )
				{
					continue;
				}

				const b2Shape* shape = world->shapes.data + candidate->shapeId;
				b2RayCastInput input = { p, translation, 1.0f };
				b2CastOutput output1 = b2RayCastShape( &input, shape, candidate->transform );

				if ( output1.hit == false )
				{
					// A ray that ends within the slop of the surface is treated like a hit: the particle
					// keeps the slop distance, so a slightly different body motion does not put it inside.
					if ( end.x < cb.lowerBound.x - slop || cb.upperBound.x + slop < end.x || end.y < cb.lowerBound.y - slop ||
						 cb.upperBound.y + slop < end.y )
					{
						continue;
					}

					float distance;
					b2Vec2 n;
					b2ParticleShapeDistance( shape, candidate->transform, end, &distance, &n );
					if ( distance < 0.0f || slop <= distance || b2Dot( translation, n ) >= 0.0f )
					{
						continue;
					}

					b2Vec2 newVelocity = b2MulAdd( v, ( slop - distance ) * inv_dt, n );
					if ( candidate->invMass > 0.0f && ( flags[a] & b2_wallParticle ) == 0 )
					{
						b2ParticleBodyImpulse* impulse = b2Array_Emplace( output->impulses );
						impulse->bodyId = candidate->bodyId;
						impulse->point = b2MulSub( end, distance, n );
						impulse->impulse = b2MulSV( particleMass, b2Sub( v, newVelocity ) );
					}

					v = newVelocity;
					continue;
				}

				// A zero normal means the ray started inside the shape. LiquidFun reports no hit then.
				// Shallow penetration is resolved along the shape normal instead.
				if ( output1.normal.x == 0.0f && output1.normal.y == 0.0f )
				{
					float distance;
					b2Vec2 n;
					b2ParticleShapeDistance( shape, candidate->transform, p, &distance, &n );
					if ( distance >= 0.0f || -distance > maxPushOut )
					{
						continue;
					}

					// Move the relative end position out to the slop distance along the normal
					b2Vec2 surface = b2MulSub( p, distance, n );
					float separation = b2Dot( b2Sub( end, surface ), n );
					if ( separation >= slop )
					{
						continue;
					}

					b2Vec2 newVelocity = b2MulAdd( v, ( slop - separation ) * inv_dt, n );
					if ( candidate->invMass > 0.0f && ( flags[a] & b2_wallParticle ) == 0 )
					{
						b2ParticleBodyImpulse* impulse = b2Array_Emplace( output->impulses );
						impulse->bodyId = candidate->bodyId;
						impulse->point = surface;
						impulse->impulse = b2MulSV( particleMass, b2Sub( v, newVelocity ) );
					}

					v = newVelocity;
					continue;
				}

				b2Vec2 n = output1.normal;
				b2Vec2 hit = b2MulAdd( p, output1.fraction, translation );
				b2Vec2 hitVelocity = b2Add( candidate->linearVelocity,
											b2CrossSV( candidate->angularVelocity, b2Sub( hit, candidate->center ) ) );
				b2Vec2 target = b2MulAdd( b2MulAdd( hit, dt, hitVelocity ), slop, n );
				b2Vec2 newVelocity = b2MulSV( inv_dt, b2Sub( target, p ) );

				// Wall particles have infinite mass and do not push bodies
				if ( candidate->invMass > 0.0f && ( flags[a] & b2_wallParticle ) == 0 )
				{
					b2ParticleBodyImpulse* impulse = b2Array_Emplace( output->impulses );
					impulse->bodyId = candidate->bodyId;
					impulse->point = hit;
					impulse->impulse = b2MulSV( particleMass, b2Sub( v, newVelocity ) );
				}

				v = newVelocity;
			}

			velocities[a] = v;
		}
	}
}

// Serial: apply the deferred collision impulses in strip order. Bodies hit by particles are woken.
void b2ParticleApplyCollisionImpulsesStage( b2ParticleSystem* system, b2ParticleStepContext* context, int stripStart,
											int stripEnd, int workerIndex )
{
	B2_UNUSED( workerIndex );

	b2World* world = context->world;
	float maxLinearSpeed = world->maxLinearSpeed;
	bool woke = false;

	for ( int s = stripStart; s < stripEnd; ++s )
	{
		b2ParticleStripOutput* output = system->stripOutputs.data + s;
		int impulseCount = output->impulses.count;
		for ( int i = 0; i < impulseCount; ++i )
		{
			const b2ParticleBodyImpulse* impulse = output->impulses.data + i;
			b2Body* body = b2Array_Get( world->bodies, impulse->bodyId );
			if ( body->type != b2_dynamicBody || body->setIndex == b2_disabledSet )
			{
				continue;
			}

			if ( body->setIndex >= b2_firstSleepingSet )
			{
				woke = b2WakeBody( world, body ) || woke;
			}

			if ( body->setIndex != b2_awakeSet )
			{
				continue;
			}

			b2SolverSet* set = b2Array_Get( world->solverSets, b2_awakeSet );
			b2BodyState* state = b2Array_Get( set->bodyStates, body->localIndex );
			b2BodySim* bodySim = b2Array_Get( set->bodySims, body->localIndex );
			b2Vec2 center = b2SubPos( bodySim->center, system->origin );
			b2ApplyParticleImpulseToBody( world, impulse->bodyId, state, bodySim->invMass, bodySim->invInertia, center,
										  impulse->point, impulse->impulse, maxLinearSpeed );
		}

		b2Array_Clear( output->impulses );
	}

	if ( woke )
	{
		b2RefreshParticleBodyRefs( world, system );
	}
}

// As LiquidFun SolveWall
void b2ParticleWallStage( b2ParticleSystem* system, b2ParticleStepContext* context, int stripStart, int stripEnd,
						  int workerIndex )
{
	B2_UNUSED( context, workerIndex );

	b2Vec2* velocities = system->buffers.velocities;
	const uint32_t* flags = system->buffers.flags;

	for ( int s = stripStart; s < stripEnd; ++s )
	{
		const b2ParticleStrip* strip = system->strips.data + s;
		for ( int i = strip->start; i < strip->end; ++i )
		{
			if ( flags[i] & b2_wallParticle )
			{
				velocities[i] = b2Vec2_zero;
			}
		}
	}
}

// The particle positions are updated only at the end of the iteration, as LiquidFun Solve
void b2ParticleIntegrateStage( b2ParticleSystem* system, b2ParticleStepContext* context, int stripStart, int stripEnd,
							   int workerIndex )
{
	B2_UNUSED( workerIndex );

	float dt = context->dt;
	b2Vec2* positions = system->buffers.positions;
	const b2Vec2* velocities = system->buffers.velocities;

	for ( int s = stripStart; s < stripEnd; ++s )
	{
		const b2ParticleStrip* strip = system->strips.data + s;
		for ( int i = strip->start; i < strip->end; ++i )
		{
			positions[i] = b2MulAdd( positions[i], dt, velocities[i] );
		}
	}
}

// M2 stages

// Velocity of a touched body at a point, zero for bodies that are not awake
static b2Vec2 b2GetBodyRefVelocity( const b2ParticleBodyRef* ref, b2Vec2 point )
{
	if ( ref->state == NULL )
	{
		return b2Vec2_zero;
	}
	return b2Add( ref->state->linearVelocity, b2CrossSV( ref->state->angularVelocity, b2Sub( point, ref->center ) ) );
}

// As LiquidFun SolveLifetimes, once per step before the zombies are removed. Serial.
void b2ParticleLifetimesStage( b2ParticleSystem* system, b2ParticleStepContext* context, int stripStart, int stripEnd,
							   int workerIndex )
{
	B2_UNUSED( stripStart, stripEnd, workerIndex );
	if ( context->iteration == 0 )
	{
		b2SolveParticleLifetimes( system, context->world->stepContext->dt );
	}
}

// As LiquidFun TestPoint of a fixture: edges and chains have no area
static bool b2ParticleShapeTestPoint( const b2Shape* shape, b2Transform xf, b2Vec2 p )
{
	b2Vec2 localPoint = b2InvTransformPoint( xf, p );
	switch ( shape->type )
	{
		case b2_circleShape:
			return b2PointInCircle( &shape->circle, localPoint );
		case b2_capsuleShape:
			return b2PointInCapsule( &shape->capsule, localPoint );
		case b2_polygonShape:
		{
			const b2Polygon* polygon = &shape->polygon;
			if ( polygon->radius > 0.0f )
			{
				return b2PointInPolygon( polygon, localPoint );
			}

			for ( int i = 0; i < polygon->count; ++i )
			{
				float dot = b2Dot( polygon->normals[i], b2Sub( localPoint, polygon->vertices[i] ) );
				if ( dot > 0.0f )
				{
					return false;
				}
			}
			return true;
		}
		default:
			return false;
	}
}

// As LiquidFun RemoveSpuriousBodyContacts, per strip on the strip output before the merge. Body
// contacts of a strip are sorted by particle index, each particle's contacts are sorted by decreasing
// weight (stable) and filtered with b2ParticleBodyContactRemovePredicate.
void b2ParticleStrictContactStage( b2ParticleSystem* system, b2ParticleStepContext* context, int stripStart,
								   int stripEnd, int workerIndex )
{
	B2_UNUSED( workerIndex );

	// Max number of contacts processed per particle, from nearest to farthest. This must be at least 2
	// for correctness with concave shapes; 3 was experimentally arrived at as looking reasonable.
	const int maxContactsPerPoint = 3;

	b2World* world = context->world;
	const b2Vec2* positions = system->buffers.positions;
	float diameter = system->diameter;

	for ( int s = stripStart; s < stripEnd; ++s )
	{
		b2ParticleStripOutput* output = system->stripOutputs.data + s;
		b2ParticleBodyContact* contacts = output->bodyContacts.data;
		int* bodies = output->bodyContactBodies.data;
		int n = output->bodyContacts.count;

		// Sort by decreasing weight within each particle
		for ( int i = 0; i < n; )
		{
			int j = i + 1;
			while ( j < n && contacts[j].particleIndex == contacts[i].particleIndex )
			{
				j += 1;
			}

			for ( int k = i + 1; k < j; ++k )
			{
				b2ParticleBodyContact contact = contacts[k];
				int body = bodies[k];
				int m = k;
				while ( m > i && contacts[m - 1].weight < contact.weight )
				{
					contacts[m] = contacts[m - 1];
					bodies[m] = bodies[m - 1];
					m -= 1;
				}
				contacts[m] = contact;
				bodies[m] = body;
			}

			i = j;
		}

		int write = 0;
		int lastIndex = B2_NULL_INDEX;
		int currentContacts = 0;
		for ( int k = 0; k < n; ++k )
		{
			b2ParticleBodyContact contact = contacts[k];
			if ( contact.particleIndex != lastIndex )
			{
				currentContacts = 0;
				lastIndex = contact.particleIndex;
			}

			bool keep = true;
			if ( currentContacts++ > maxContactsPerPoint )
			{
				keep = false;
			}
			else
			{
				// Project along inverse normal (as returned in the contact) to get the point to check.
				b2Vec2 offset = b2MulSV( diameter * ( 1.0f - contact.weight ), contact.normal );
				b2Vec2 pos = b2Add( positions[contact.particleIndex], offset );

				int shapeIndex = contact.shapeId.index1 - 1;
				const b2Shape* shape = world->shapes.data + shapeIndex;
				const b2ParticleShapeCandidate* candidate = NULL;
				for ( int c = 0; c < output->candidates.count; ++c )
				{
					if ( output->candidates.data[c].shapeId == shapeIndex )
					{
						candidate = output->candidates.data + c;
						break;
					}
				}

				// pos is now a point projected back along the contact normal to the contact distance. If
				// the surface makes sense for a contact, pos will now lie on or in the fixture generating
				if ( candidate != NULL && b2ParticleShapeTestPoint( shape, candidate->transform, pos ) == false )
				{
					float distance;
					b2Vec2 normal;
					b2ParticleShapeDistance( shape, candidate->transform, pos, &distance, &normal );
					keep = distance < B2_LINEAR_SLOP;
				}
			}

			if ( keep )
			{
				contacts[write] = contact;
				bodies[write] = bodies[k];
				write += 1;
			}
		}

		output->bodyContacts.count = write;
		output->bodyContactBodies.count = write;
	}
}

// As LiquidFun ComputeDepth. Serial.
void b2ParticleDepthStage( b2ParticleSystem* system, b2ParticleStepContext* context, int stripStart, int stripEnd,
						   int workerIndex )
{
	B2_UNUSED( stripStart, stripEnd, workerIndex );

	b2World* world = context->world;
	b2ParticleGroup* groups = world->particleGroups.data;
	const int* groupIndices = system->buffers.groupIndices;
	const b2ParticleContact* contacts = system->contacts.data;
	int contactCount = system->contacts.count;
	int count = system->count;

	int* contactGroups =
		b2StackAlloc( &world->stack, b2MaxInt( 1, contactCount ) * (int)sizeof( int ), "depth contacts" );
	int contactGroupsCount = 0;
	for ( int k = 0; k < contactCount; k++ )
	{
		int groupA = groupIndices[contacts[k].indexA];
		int groupB = groupIndices[contacts[k].indexB];
		if ( groupA != B2_NULL_INDEX && groupA == groupB &&
			 ( groups[groupA].groupFlags & b2_particleGroupNeedsUpdateDepth ) )
		{
			contactGroups[contactGroupsCount++] = k;
		}
	}

	int groupCapacity = world->particleGroups.count;
	bool* updating = b2StackAlloc( &world->stack, b2MaxInt( 1, groupCapacity ) * (int)sizeof( bool ), "depth groups" );
	memset( updating, 0, groupCapacity * sizeof( bool ) );
	for ( int i = 0; i < system->groupIds.count; ++i )
	{
		b2ParticleGroup* group = groups + system->groupIds.data[i];
		if ( group->groupFlags & b2_particleGroupNeedsUpdateDepth )
		{
			updating[group->id] = true;
			b2SetGroupFlagsInternal( system, group, group->groupFlags & ~(uint32_t)b2_particleGroupNeedsUpdateDepth );
		}
	}

	float* depths = system->buffers.depths;
	if ( depths != NULL )
	{
		float* accumulations = system->accumulations;
		for ( int i = 0; i < count; i++ )
		{
			int g = groupIndices[i];
			if ( g != B2_NULL_INDEX && updating[g] )
			{
				accumulations[i] = 0.0f;
			}
		}

		// Compute sum of weight of contacts except between different groups.
		for ( int k = 0; k < contactGroupsCount; k++ )
		{
			const b2ParticleContact* contact = contacts + contactGroups[k];
			accumulations[contact->indexA] += contact->weight;
			accumulations[contact->indexB] += contact->weight;
		}

		for ( int i = 0; i < count; i++ )
		{
			int g = groupIndices[i];
			if ( g != B2_NULL_INDEX && updating[g] )
			{
				float w = accumulations[i];
				depths[i] = w < 0.8f ? 0.0f : FLT_MAX;
			}
		}

		// The number of iterations is equal to particle number from the deepest particle to the
		// nearest surface particle, and in general it is smaller than sqrt of total particle number.
		int iterationCount = (int)sqrtf( (float)count );
		for ( int t = 0; t < iterationCount; t++ )
		{
			bool updated = false;
			for ( int k = 0; k < contactGroupsCount; k++ )
			{
				const b2ParticleContact* contact = contacts + contactGroups[k];
				int a = contact->indexA;
				int b = contact->indexB;
				float r = 1.0f - contact->weight;
				float ap0 = depths[a];
				float bp0 = depths[b];
				float ap1 = bp0 + r;
				float bp1 = ap0 + r;
				if ( ap0 > ap1 )
				{
					depths[a] = ap1;
					updated = true;
				}
				if ( bp0 > bp1 )
				{
					depths[b] = bp1;
					updated = true;
				}
			}

			if ( updated == false )
			{
				break;
			}
		}

		float diameter = system->diameter;
		for ( int i = 0; i < count; i++ )
		{
			int g = groupIndices[i];
			if ( g != B2_NULL_INDEX && updating[g] )
			{
				float p = depths[i];
				depths[i] = p < FLT_MAX ? p * diameter : 0.0f;
			}
		}
	}

	b2StackFree( &world->stack, updating );
	b2StackFree( &world->stack, contactGroups );
}

// As LiquidFun SolveViscous, body contact part. The body impulse is deferred.
void b2ParticleViscousBodyStage( b2ParticleSystem* system, b2ParticleStepContext* context, int stripStart, int stripEnd,
								 int workerIndex )
{
	B2_UNUSED( context, workerIndex );

	float viscousStrength = system->def.viscousStrength;
	float invMass = b2GetParticleInvMass( system );
	const b2Vec2* positions = system->buffers.positions;
	b2Vec2* velocities = system->buffers.velocities;
	const uint32_t* flags = system->buffers.flags;
	const b2ParticleBodyContact* bodyContacts = system->bodyContacts.data;
	const int* bodyContactRefs = system->bodyContactRefs.data;
	const b2ParticleBodyRef* bodyRefs = system->bodyRefs.data;
	b2Vec2* impulses = system->bodyContactImpulses.data;

	for ( int s = stripStart; s < stripEnd; ++s )
	{
		const b2ParticleStrip* strip = system->strips.data + s;
		for ( int k = strip->bodyContactStart; k < strip->bodyContactEnd; ++k )
		{
			const b2ParticleBodyContact* contact = bodyContacts + k;
			int a = contact->particleIndex;
			if ( ( flags[a] & b2_viscousParticle ) == 0 )
			{
				impulses[k] = b2Vec2_zero;
				continue;
			}

			float w = contact->weight;
			float m = contact->mass;
			b2Vec2 p = positions[a];
			b2Vec2 v = b2Sub( b2GetBodyRefVelocity( bodyRefs + bodyContactRefs[k], p ), velocities[a] );
			b2Vec2 f = b2MulSV( viscousStrength * m * w, v );
			velocities[a] = b2MulAdd( velocities[a], invMass, f );
			impulses[k] = b2Neg( f );
		}
	}
}

// As LiquidFun SolveViscous, particle contact part. Colored.
void b2ParticleViscousStage( b2ParticleSystem* system, b2ParticleStepContext* context, int stripStart, int stripEnd,
							 int workerIndex )
{
	B2_UNUSED( context, workerIndex );

	float viscousStrength = system->def.viscousStrength;
	b2Vec2* velocities = system->buffers.velocities;
	const b2ParticleContact* contacts = system->contacts.data;

	for ( int s = stripStart; s < stripEnd; ++s )
	{
		const b2ParticleStrip* strip = system->strips.data + s;
		for ( int k = strip->contactStart; k < strip->contactEnd; ++k )
		{
			const b2ParticleContact* contact = contacts + k;
			if ( ( contact->flags & b2_viscousParticle ) == 0 )
			{
				continue;
			}

			int a = contact->indexA;
			int b = contact->indexB;
			float w = contact->weight;
			b2Vec2 v = b2Sub( velocities[b], velocities[a] );
			b2Vec2 f = b2MulSV( viscousStrength * w, v );
			velocities[a] = b2Add( velocities[a], f );
			velocities[b] = b2Sub( velocities[b], f );
		}
	}
}

// As LiquidFun SolveRepulsive. Colored.
void b2ParticleRepulsiveStage( b2ParticleSystem* system, b2ParticleStepContext* context, int stripStart, int stripEnd,
							   int workerIndex )
{
	B2_UNUSED( workerIndex );

	float repulsiveStrength = system->def.repulsiveStrength * b2GetCriticalVelocity( system, context );
	b2Vec2* velocities = system->buffers.velocities;
	const int* groupIndices = system->buffers.groupIndices;
	const b2ParticleContact* contacts = system->contacts.data;

	for ( int s = stripStart; s < stripEnd; ++s )
	{
		const b2ParticleStrip* strip = system->strips.data + s;
		for ( int k = strip->contactStart; k < strip->contactEnd; ++k )
		{
			const b2ParticleContact* contact = contacts + k;
			if ( ( contact->flags & b2_repulsiveParticle ) == 0 )
			{
				continue;
			}

			int a = contact->indexA;
			int b = contact->indexB;
			if ( groupIndices[a] != groupIndices[b] )
			{
				float w = contact->weight;
				b2Vec2 n = contact->normal;
				b2Vec2 f = b2MulSV( repulsiveStrength * w, n );
				velocities[a] = b2Sub( velocities[a], f );
				velocities[b] = b2Add( velocities[b], f );
			}
		}
	}
}

// As LiquidFun SolvePowder. Colored.
void b2ParticlePowderStage( b2ParticleSystem* system, b2ParticleStepContext* context, int stripStart, int stripEnd,
							int workerIndex )
{
	B2_UNUSED( workerIndex );

	float powderStrength = system->def.powderStrength * b2GetCriticalVelocity( system, context );
	float minWeight = 1.0f - B2_PARTICLE_STRIDE;
	b2Vec2* velocities = system->buffers.velocities;
	const b2ParticleContact* contacts = system->contacts.data;

	for ( int s = stripStart; s < stripEnd; ++s )
	{
		const b2ParticleStrip* strip = system->strips.data + s;
		for ( int k = strip->contactStart; k < strip->contactEnd; ++k )
		{
			const b2ParticleContact* contact = contacts + k;
			if ( ( contact->flags & b2_powderParticle ) == 0 )
			{
				continue;
			}

			float w = contact->weight;
			if ( w > minWeight )
			{
				int a = contact->indexA;
				int b = contact->indexB;
				b2Vec2 n = contact->normal;
				b2Vec2 f = b2MulSV( powderStrength * ( w - minWeight ), n );
				velocities[a] = b2Sub( velocities[a], f );
				velocities[b] = b2Add( velocities[b], f );
			}
		}
	}
}

// As LiquidFun SolveTensile, clearing the accumulation. Per strip.
void b2ParticleTensileClearStage( b2ParticleSystem* system, b2ParticleStepContext* context, int stripStart,
								  int stripEnd, int workerIndex )
{
	B2_UNUSED( context, workerIndex );

	b2Vec2* accumulations2 = system->accumulations2;
	for ( int s = stripStart; s < stripEnd; ++s )
	{
		const b2ParticleStrip* strip = system->strips.data + s;
		for ( int i = strip->start; i < strip->end; ++i )
		{
			accumulations2[i] = b2Vec2_zero;
		}
	}
}

// As LiquidFun SolveTensile, first pass. Colored.
void b2ParticleTensileAccumulateStage( b2ParticleSystem* system, b2ParticleStepContext* context, int stripStart,
									   int stripEnd, int workerIndex )
{
	B2_UNUSED( context, workerIndex );

	b2Vec2* accumulations2 = system->accumulations2;
	const b2ParticleContact* contacts = system->contacts.data;

	for ( int s = stripStart; s < stripEnd; ++s )
	{
		const b2ParticleStrip* strip = system->strips.data + s;
		for ( int k = strip->contactStart; k < strip->contactEnd; ++k )
		{
			const b2ParticleContact* contact = contacts + k;
			if ( ( contact->flags & b2_tensileParticle ) == 0 )
			{
				continue;
			}

			int a = contact->indexA;
			int b = contact->indexB;
			float w = contact->weight;
			b2Vec2 n = contact->normal;
			b2Vec2 weightedNormal = b2MulSV( ( 1.0f - w ) * w, n );
			accumulations2[a] = b2Sub( accumulations2[a], weightedNormal );
			accumulations2[b] = b2Add( accumulations2[b], weightedNormal );
		}
	}
}

// As LiquidFun SolveTensile, second pass. Colored.
void b2ParticleTensileStage( b2ParticleSystem* system, b2ParticleStepContext* context, int stripStart, int stripEnd,
							 int workerIndex )
{
	B2_UNUSED( workerIndex );

	float criticalVelocity = b2GetCriticalVelocity( system, context );
	float pressureStrength = system->def.surfaceTensionPressureStrength * criticalVelocity;
	float normalStrength = system->def.surfaceTensionNormalStrength * criticalVelocity;
	float maxVelocityVariation = B2_MAX_PARTICLE_FORCE * criticalVelocity;
	const b2Vec2* accumulations2 = system->accumulations2;
	const float* weights = system->weights;
	b2Vec2* velocities = system->buffers.velocities;
	const b2ParticleContact* contacts = system->contacts.data;

	for ( int s = stripStart; s < stripEnd; ++s )
	{
		const b2ParticleStrip* strip = system->strips.data + s;
		for ( int k = strip->contactStart; k < strip->contactEnd; ++k )
		{
			const b2ParticleContact* contact = contacts + k;
			if ( ( contact->flags & b2_tensileParticle ) == 0 )
			{
				continue;
			}

			int a = contact->indexA;
			int b = contact->indexB;
			float w = contact->weight;
			b2Vec2 n = contact->normal;
			float h = weights[a] + weights[b];
			b2Vec2 sv = b2Sub( accumulations2[b], accumulations2[a] );
			float fn =
				b2MinFloat( pressureStrength * ( h - 2.0f ) + normalStrength * b2Dot( sv, n ), maxVelocityVariation ) *
				w;
			b2Vec2 f = b2MulSV( fn, n );
			velocities[a] = b2Sub( velocities[a], f );
			velocities[b] = b2Add( velocities[b], f );
		}
	}
}

// As LiquidFun SolveSolid. Colored.
void b2ParticleSolidStage( b2ParticleSystem* system, b2ParticleStepContext* context, int stripStart, int stripEnd,
						   int workerIndex )
{
	B2_UNUSED( workerIndex );

	const float* depths = system->buffers.depths;
	if ( depths == NULL )
	{
		return;
	}

	float ejectionStrength = context->inv_dt * system->def.ejectionStrength;
	b2Vec2* velocities = system->buffers.velocities;
	const int* groupIndices = system->buffers.groupIndices;
	const b2ParticleContact* contacts = system->contacts.data;

	for ( int s = stripStart; s < stripEnd; ++s )
	{
		const b2ParticleStrip* strip = system->strips.data + s;
		for ( int k = strip->contactStart; k < strip->contactEnd; ++k )
		{
			const b2ParticleContact* contact = contacts + k;
			int a = contact->indexA;
			int b = contact->indexB;
			if ( groupIndices[a] != groupIndices[b] )
			{
				float w = contact->weight;
				b2Vec2 n = contact->normal;
				float h = depths[a] + depths[b];
				b2Vec2 f = b2MulSV( ejectionStrength * h * w, n );
				velocities[a] = b2Sub( velocities[a], f );
				velocities[b] = b2Add( velocities[b], f );
			}
		}
	}
}

// As LiquidFun b2ParticleColor::MixColors
static void b2MixParticleColors( b2ParticleColor* colorA, b2ParticleColor* colorB, int strength )
{
	uint8_t dr = (uint8_t)( ( strength * ( colorB->r - colorA->r ) ) >> 8 );
	uint8_t dg = (uint8_t)( ( strength * ( colorB->g - colorA->g ) ) >> 8 );
	uint8_t db = (uint8_t)( ( strength * ( colorB->b - colorA->b ) ) >> 8 );
	uint8_t da = (uint8_t)( ( strength * ( colorB->a - colorA->a ) ) >> 8 );
	colorA->r += dr;
	colorA->g += dg;
	colorA->b += db;
	colorA->a += da;
	colorB->r -= dr;
	colorB->g -= dg;
	colorB->b -= db;
	colorB->a -= da;
}

// As LiquidFun SolveColorMixing. Colored.
void b2ParticleColorMixingStage( b2ParticleSystem* system, b2ParticleStepContext* context, int stripStart, int stripEnd,
								 int workerIndex )
{
	B2_UNUSED( context, workerIndex );

	b2ParticleColor* colors = system->buffers.colors;
	int colorMixing128 = (int)( 128.0f * system->def.colorMixingStrength );
	if ( colorMixing128 == 0 || colors == NULL )
	{
		return;
	}

	const uint32_t* flags = system->buffers.flags;
	const b2ParticleContact* contacts = system->contacts.data;

	for ( int s = stripStart; s < stripEnd; ++s )
	{
		const b2ParticleStrip* strip = system->strips.data + s;
		for ( int k = strip->contactStart; k < strip->contactEnd; ++k )
		{
			const b2ParticleContact* contact = contacts + k;
			int a = contact->indexA;
			int b = contact->indexB;
			if ( flags[a] & flags[b] & b2_colorMixingParticle )
			{
				b2MixParticleColors( colors + a, colors + b, colorMixing128 );
			}
		}
	}
}

// One iteration of LiquidFun SolveStaticPressure, per strip. LiquidFun computes
//     p_i = (Sum_for_j(p_j * w_ij) + pressurePerWeight * (w_i - b2_minParticleWeight)) / (w_i + relaxation)
// for all particles from the values of the previous iteration (Jacobi), so the values are double
// buffered: even iterations read the static pressures and write the scratch buffer, odd iterations the
// reverse. Each strip only writes its own particles. The contacts of a particle in strip s are owned
// by strips s - 1 and s, which are accumulated in contact order, so the sums are the same as
// LiquidFun's scatter over all contacts.
void b2ParticleStaticPressureIteration( b2ParticleSystem* system, b2ParticleStepContext* context, int stripStart,
										int stripEnd, int iteration )
{
	float criticalPressure = b2GetCriticalPressure( system, context );
	float pressurePerWeight = system->def.staticPressureStrength * criticalPressure;
	float maxPressure = B2_MAX_PARTICLE_PRESSURE * criticalPressure;
	float relaxation = system->def.staticPressureRelaxation;
	const float* source = ( iteration & 1 ) == 0 ? system->buffers.staticPressures : system->staticPressureScratch;
	float* target = ( iteration & 1 ) == 0 ? system->staticPressureScratch : system->buffers.staticPressures;
	float* accumulations = system->accumulations;
	const float* weights = system->weights;
	const uint32_t* flags = system->buffers.flags;
	const b2ParticleContact* contacts = system->contacts.data;

	for ( int s = stripStart; s < stripEnd; ++s )
	{
		const b2ParticleStrip* strip = system->strips.data + s;
		int start = strip->start;
		int end = strip->end;
		for ( int i = start; i < end; ++i )
		{
			accumulations[i] = 0.0f;
		}

		if ( s > 0 )
		{
			// Contacts of the previous strip whose particle b is in this strip
			const b2ParticleStrip* previous = strip - 1;
			for ( int k = previous->contactStart; k < previous->contactEnd; ++k )
			{
				const b2ParticleContact* contact = contacts + k;
				if ( ( contact->flags & b2_staticPressureParticle ) && contact->indexB >= start )
				{
					accumulations[contact->indexB] += contact->weight * source[contact->indexA]; // b <- a
				}
			}
		}

		for ( int k = strip->contactStart; k < strip->contactEnd; ++k )
		{
			const b2ParticleContact* contact = contacts + k;
			if ( contact->flags & b2_staticPressureParticle )
			{
				int a = contact->indexA;
				int b = contact->indexB;
				float w = contact->weight;
				accumulations[a] += w * source[b]; // a <- b
				if ( b < end )
				{
					accumulations[b] += w * source[a]; // b <- a
				}
			}
		}

		for ( int i = start; i < end; ++i )
		{
			float w = weights[i];
			if ( flags[i] & b2_staticPressureParticle )
			{
				float wh = accumulations[i];
				float h = ( wh + pressurePerWeight * ( w - B2_MIN_PARTICLE_WEIGHT ) ) / ( w + relaxation );
				target[i] = b2ClampFloat( h, 0.0f, maxPressure );
			}
			else
			{
				target[i] = 0.0f;
			}
		}
	}
}

// Serial: run the static pressure iterations beyond the parallel ones, then make sure the result is in
// the static pressure buffer.
void b2ParticleStaticPressureFinishStage( b2ParticleSystem* system, b2ParticleStepContext* context, int stripStart,
										  int stripEnd, int workerIndex )
{
	B2_UNUSED( workerIndex );

	int iterationCount = system->def.staticPressureIterations;
	for ( int t = B2_PARTICLE_PARALLEL_STATIC_PRESSURE_ITERATIONS; t < iterationCount; ++t )
	{
		b2ParticleStaticPressureIteration( system, context, stripStart, stripEnd, t );
	}

	if ( iterationCount & 1 )
	{
		float* result = system->staticPressureScratch;
		system->staticPressureScratch = system->buffers.staticPressures;
		system->buffers.staticPressures = result;
	}
}

// As LiquidFun SolveExtraDamping, which only has a body contact part. The body impulse is deferred.
void b2ParticleExtraDampingBodyStage( b2ParticleSystem* system, b2ParticleStepContext* context, int stripStart,
									  int stripEnd, int workerIndex )
{
	B2_UNUSED( context, workerIndex );

	float invMass = b2GetParticleInvMass( system );
	const b2Vec2* positions = system->buffers.positions;
	b2Vec2* velocities = system->buffers.velocities;
	const uint32_t* flags = system->buffers.flags;
	const b2ParticleBodyContact* bodyContacts = system->bodyContacts.data;
	const int* bodyContactRefs = system->bodyContactRefs.data;
	const b2ParticleBodyRef* bodyRefs = system->bodyRefs.data;
	b2Vec2* impulses = system->bodyContactImpulses.data;

	for ( int s = stripStart; s < stripEnd; ++s )
	{
		const b2ParticleStrip* strip = system->strips.data + s;
		for ( int k = strip->bodyContactStart; k < strip->bodyContactEnd; ++k )
		{
			const b2ParticleBodyContact* contact = bodyContacts + k;
			int a = contact->particleIndex;
			impulses[k] = b2Vec2_zero;
			if ( ( flags[a] & B2_PARTICLE_EXTRA_DAMPING_FLAGS ) == 0 )
			{
				continue;
			}

			float m = contact->mass;
			b2Vec2 n = contact->normal;
			b2Vec2 p = positions[a];
			b2Vec2 v = b2Sub( b2GetBodyRefVelocity( bodyRefs + bodyContactRefs[k], p ), velocities[a] );
			float vn = b2Dot( v, n );
			if ( vn < 0.0f )
			{
				b2Vec2 f = b2MulSV( 0.5f * m * vn, n );
				velocities[a] = b2MulAdd( velocities[a], invMass, f );
				impulses[k] = b2Neg( f );
			}
		}
	}
}

// LiquidFun computes the group statistics lazily on first use in an iteration. Rigid groups first use
// them in SolveRigidDamping, so they are computed here for all groups, in one ordered pass. Serial.
void b2ParticleRigidStatisticsStage( b2ParticleSystem* system, b2ParticleStepContext* context, int stripStart,
									 int stripEnd, int workerIndex )
{
	B2_UNUSED( stripStart, stripEnd, workerIndex );
	b2UpdateGroupStatistics( context->world, system );
}

static bool b2IsRigidGroupIndex( const b2ParticleGroup* groups, int groupIndex )
{
	return groupIndex != B2_NULL_INDEX && ( groups[groupIndex].groupFlags & b2_rigidParticleGroup ) != 0;
}

// As LiquidFun GetLinearVelocity
static b2Vec2 b2GetGroupOrParticleVelocity( const b2ParticleGroup* groups, const b2Vec2* velocities, int groupIndex,
											int particleIndex, b2Vec2 point )
{
	if ( b2IsRigidGroupIndex( groups, groupIndex ) )
	{
		const b2ParticleGroup* group = groups + groupIndex;
		return b2Add( group->linearVelocity, b2CrossSV( group->angularVelocity, b2Sub( point, group->center ) ) );
	}
	return velocities[particleIndex];
}

typedef struct b2DampingParameter
{
	float invMass;
	float invInertia;
	float tangentDistance;
} b2DampingParameter;

// As LiquidFun InitDampingParameter
static b2DampingParameter b2InitDampingParameter( float mass, float inertia, b2Vec2 center, b2Vec2 point,
												  b2Vec2 normal )
{
	b2DampingParameter param;
	param.invMass = mass > 0.0f ? 1.0f / mass : 0.0f;
	param.invInertia = inertia > 0.0f ? 1.0f / inertia : 0.0f;
	param.tangentDistance = b2Cross( b2Sub( point, center ), normal );
	return param;
}

// As LiquidFun InitDampingParameterWithRigidGroupOrParticle
static b2DampingParameter b2InitGroupOrParticleDamping( const b2ParticleSystem* system, const b2ParticleGroup* groups,
														bool isRigidGroup, int groupIndex, int particleIndex,
														b2Vec2 point, b2Vec2 normal )
{
	if ( isRigidGroup )
	{
		const b2ParticleGroup* group = groups + groupIndex;
		return b2InitDampingParameter( group->mass, group->inertia, group->center, point, normal );
	}

	uint32_t flags = system->buffers.flags[particleIndex];
	return b2InitDampingParameter( ( flags & b2_wallParticle ) ? 0.0f : b2GetParticleMass( system ), 0.0f, point, point,
								   normal );
}

// As LiquidFun ComputeDampingImpulse
static float b2ComputeDampingImpulse( b2DampingParameter a, b2DampingParameter b, float normalVelocity )
{
	float invMass = a.invMass + a.invInertia * a.tangentDistance * a.tangentDistance + b.invMass +
					b.invInertia * b.tangentDistance * b.tangentDistance;
	return invMass > 0.0f ? normalVelocity / invMass : 0.0f;
}

// As LiquidFun ApplyDamping
static void b2ApplyDamping( b2ParticleSystem* system, b2ParticleGroup* groups, b2DampingParameter param,
							bool isRigidGroup, int groupIndex, int particleIndex, float impulse, b2Vec2 normal )
{
	if ( isRigidGroup )
	{
		b2ParticleGroup* group = groups + groupIndex;
		group->linearVelocity = b2MulAdd( group->linearVelocity, impulse * param.invMass, normal );
		group->angularVelocity += impulse * param.tangentDistance * param.invInertia;
	}
	else
	{
		b2Vec2* velocities = system->buffers.velocities;
		velocities[particleIndex] = b2MulAdd( velocities[particleIndex], impulse * param.invMass, normal );
	}
}

// A body contact of a rigid group particle with its key for the rigid damping order
typedef struct b2RigidDampingItem
{
	int shapeIndex;
	float row;
	float x;
	float y;
	int contactIndex;
} b2RigidDampingItem;

static int b2CompareRigidDampingItems( const void* a, const void* b )
{
	const b2RigidDampingItem* itemA = a;
	const b2RigidDampingItem* itemB = b;
	if ( itemA->shapeIndex != itemB->shapeIndex )
	{
		return itemA->shapeIndex < itemB->shapeIndex ? -1 : 1;
	}

	if ( itemA->row != itemB->row )
	{
		return itemA->row < itemB->row ? -1 : 1;
	}

	if ( itemA->x != itemB->x )
	{
		return itemA->x < itemB->x ? -1 : 1;
	}

	if ( itemA->y != itemB->y )
	{
		return itemA->y < itemB->y ? -1 : 1;
	}

	return itemA->contactIndex < itemB->contactIndex ? -1 : ( itemA->contactIndex > itemB->contactIndex ? 1 : 0 );
}

// As LiquidFun SolveRigidDamping. Serial: it writes group velocities and applies body impulses
// immediately, as LiquidFun.
//
// The body contact sweep is sequential, so the rotation a rigid group picks up on impact depends on the
// contact order. Body contacts are in particle order, which follows the grid with the longer axis of
// the particle bounds as the major axis, so the result would change when the fluid's bounding box
// changes aspect. The rigid group contacts are therefore visited in an order that does not depend on
// the grid: by shape, then by row of one diameter in y, then by x, which is LiquidFun's order (per
// fixture, then the y major particle tag with x at a fine resolution).
void b2ParticleRigidDampingStage( b2ParticleSystem* system, b2ParticleStepContext* context, int stripStart,
								  int stripEnd, int workerIndex )
{
	B2_UNUSED( stripStart, stripEnd, workerIndex );

	// Apply impulse to rigid particle groups colliding with other objects to reduce relative velocity
	// at the colliding point.
	b2World* world = context->world;
	b2ParticleGroup* groups = world->particleGroups.data;
	float damping = system->def.dampingStrength;
	float maxLinearSpeed = world->maxLinearSpeed;
	const b2Vec2* positions = system->buffers.positions;
	const b2Vec2* velocities = system->buffers.velocities;
	const int* groupIndices = system->buffers.groupIndices;

	const b2ParticleBodyContact* bodyContacts = system->bodyContacts.data;
	const int* bodyContactRefs = system->bodyContactRefs.data;
	const b2ParticleBodyRef* bodyRefs = system->bodyRefs.data;
	int bodyContactCount = system->bodyContacts.count;

	// Serial stages run on the orchestrator only, so the arena is not shared
	b2RigidDampingItem* items =
		b2StackAlloc( &world->stack, b2MaxInt( 1, bodyContactCount ) * (int)sizeof( b2RigidDampingItem ), "rigid damping" );
	int itemCount = 0;
	float inverseDiameter = system->inverseDiameter;
	for ( int k = 0; k < bodyContactCount; k++ )
	{
		int a = bodyContacts[k].particleIndex;
		if ( b2IsRigidGroupIndex( groups, groupIndices[a] ) == false )
		{
			continue;
		}

		b2Vec2 p = positions[a];
		items[itemCount] = (b2RigidDampingItem){
			.shapeIndex = bodyContacts[k].shapeId.index1,
			.row = floorf( p.y * inverseDiameter ),
			.x = p.x,
			.y = p.y,
			.contactIndex = k,
		};
		itemCount += 1;
	}

	// A total order, so the result does not depend on the sort algorithm
	qsort( items, itemCount, sizeof( b2RigidDampingItem ), b2CompareRigidDampingItems );

	for ( int i = 0; i < itemCount; i++ )
	{
		int k = items[i].contactIndex;
		const b2ParticleBodyContact* contact = bodyContacts + k;
		int a = contact->particleIndex;
		int aGroup = groupIndices[a];

		const b2ParticleBodyRef* ref = bodyRefs + bodyContactRefs[k];
		b2Vec2 n = contact->normal;
		float w = contact->weight;
		b2Vec2 p = positions[a];
		b2Vec2 v =
			b2Sub( b2GetBodyRefVelocity( ref, p ), b2GetGroupOrParticleVelocity( groups, velocities, aGroup, a, p ) );
		float vn = b2Dot( v, n );
		if ( vn < 0.0f )
		{
			// The group's average velocity at particle position 'p' is pushing the particle into the body.
			b2DampingParameter paramA = b2InitGroupOrParticleDamping( system, groups, true, aGroup, a, p, n );

			// v3 bodies store the inverse mass and the inverse rotational inertia about the center of mass
			b2DampingParameter paramB;
			paramB.invMass = ref->invMass;
			paramB.invInertia = ref->invInertia;
			paramB.tangentDistance = b2Cross( b2Sub( p, ref->center ), n );

			float f = damping * b2MinFloat( w, 1.0f ) * b2ComputeDampingImpulse( paramA, paramB, vn );
			b2ApplyDamping( system, groups, paramA, true, aGroup, a, f, n );

			if ( ref->isDynamic && ref->state != NULL )
			{
				b2ApplyParticleImpulseToBody( world, ref->bodyId, ref->state, ref->invMass, ref->invInertia, ref->center,
											  p, b2MulSV( -f, n ), maxLinearSpeed );
			}
		}
	}

	b2StackFree( &world->stack, items );

	const b2ParticleContact* contacts = system->contacts.data;
	int contactCount = system->contacts.count;
	for ( int k = 0; k < contactCount; k++ )
	{
		const b2ParticleContact* contact = contacts + k;
		int a = contact->indexA;
		int b = contact->indexB;
		b2Vec2 n = contact->normal;
		float w = contact->weight;
		int aGroup = groupIndices[a];
		int bGroup = groupIndices[b];
		bool aRigid = b2IsRigidGroupIndex( groups, aGroup );
		bool bRigid = b2IsRigidGroupIndex( groups, bGroup );
		if ( aGroup != bGroup && ( aRigid || bRigid ) )
		{
			b2Vec2 p = b2MulSV( 0.5f, b2Add( positions[a], positions[b] ) );
			b2Vec2 v = b2Sub( b2GetGroupOrParticleVelocity( groups, velocities, bGroup, b, p ),
							  b2GetGroupOrParticleVelocity( groups, velocities, aGroup, a, p ) );
			float vn = b2Dot( v, n );
			if ( vn < 0.0f )
			{
				b2DampingParameter paramA = b2InitGroupOrParticleDamping( system, groups, aRigid, aGroup, a, p, n );
				b2DampingParameter paramB = b2InitGroupOrParticleDamping( system, groups, bRigid, bGroup, b, p, n );
				float f = damping * w * b2ComputeDampingImpulse( paramA, paramB, vn );
				b2ApplyDamping( system, groups, paramA, aRigid, aGroup, a, f, n );
				b2ApplyDamping( system, groups, paramB, bRigid, bGroup, b, -f, n );
			}
		}
	}
}

// The rotation of a float angle, as LiquidFun b2Rot( angle ) = ( cosf, sinf ), but the same on every
// platform and build: cosf and sinf depend on the C library, and optimized builds may merge them into
// a sincos call with different rounding. Double precision range reduction and Taylor polynomials use
// only correctly rounded operations, and the float results are the correctly rounded cosine and sine
// in all but rare halfway cases.
static b2Rot b2MakeParticleRot( float angle )
{
	const double halfPi = 1.57079632679489661923;
	double x = (double)angle;
	double k = floor( x / halfPi + 0.5 );
	double r = x - k * halfPi;
	double r2 = r * r;

	// |r| <= pi / 4, the first omitted terms are below 1e-16
	double s =
		r * ( 1.0 + r2 * ( -1.0 / 6.0 +
						   r2 * ( 1.0 / 120.0 +
								  r2 * ( -1.0 / 5040.0 +
										 r2 * ( 1.0 / 362880.0 +
												r2 * ( -1.0 / 39916800.0 +
													   r2 * ( 1.0 / 6227020800.0 + r2 * ( -1.0 / 1307674368000.0 ) ) ) ) ) ) ) );
	double c =
		1.0 + r2 * ( -1.0 / 2.0 +
					 r2 * ( 1.0 / 24.0 +
							r2 * ( -1.0 / 720.0 +
								   r2 * ( 1.0 / 40320.0 +
										  r2 * ( -1.0 / 3628800.0 +
												 r2 * ( 1.0 / 479001600.0 +
														r2 * ( -1.0 / 87178291200.0 + r2 * ( 1.0 / 20922789888000.0 ) ) ) ) ) ) ) );

	int quadrant = (int)( (int64_t)k & 3 );
	switch ( quadrant )
	{
		case 0:
			return (b2Rot){ (float)c, (float)s };
		case 1:
			return (b2Rot){ (float)-s, (float)c };
		case 2:
			return (b2Rot){ (float)-c, (float)-s };
		default:
			return (b2Rot){ (float)s, (float)-c };
	}
}

// As LiquidFun SolveRigid, per group part. Serial.
void b2ParticleRigidPrepareStage( b2ParticleSystem* system, b2ParticleStepContext* context, int stripStart,
								  int stripEnd, int workerIndex )
{
	B2_UNUSED( stripStart, stripEnd, workerIndex );

	b2World* world = context->world;
	float dt = context->dt;
	float inv_dt = context->inv_dt;
	for ( int i = 0; i < system->groupIds.count; ++i )
	{
		b2ParticleGroup* group = b2Array_Get( world->particleGroups, system->groupIds.data[i] );
		if ( ( group->groupFlags & b2_rigidParticleGroup ) == 0 )
		{
			continue;
		}

		// As LiquidFun b2Rot( angle )
		float angle = dt * group->angularVelocity;
		b2Rot rotation = b2MakeParticleRot( angle );
		b2Transform transform;
		transform.q = rotation;
		transform.p =
			b2Sub( b2MulAdd( group->center, dt, group->linearVelocity ), b2RotateVector( rotation, group->center ) );
		group->transform = b2MulTransforms( transform, group->transform );

		b2Transform velocityTransform;
		velocityTransform.p.x = inv_dt * transform.p.x;
		velocityTransform.p.y = inv_dt * transform.p.y;
		velocityTransform.q.s = inv_dt * transform.q.s;
		velocityTransform.q.c = inv_dt * ( transform.q.c - 1.0f );
		group->velocityTransform = velocityTransform;
	}
}

// As LiquidFun SolveRigid, per particle part. Per strip.
void b2ParticleRigidStage( b2ParticleSystem* system, b2ParticleStepContext* context, int stripStart, int stripEnd,
						   int workerIndex )
{
	B2_UNUSED( workerIndex );

	const b2ParticleGroup* groups = context->world->particleGroups.data;
	const b2Vec2* positions = system->buffers.positions;
	b2Vec2* velocities = system->buffers.velocities;
	const int* groupIndices = system->buffers.groupIndices;

	for ( int s = stripStart; s < stripEnd; ++s )
	{
		const b2ParticleStrip* strip = system->strips.data + s;
		for ( int i = strip->start; i < strip->end; ++i )
		{
			int g = groupIndices[i];
			if ( b2IsRigidGroupIndex( groups, g ) )
			{
				velocities[i] = b2TransformPoint( groups[g].velocityTransform, positions[i] );
			}
		}
	}
}
