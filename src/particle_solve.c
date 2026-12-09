// SPDX-FileCopyrightText: 2026 Erin Catto
// SPDX-License-Identifier: MIT

#include "body.h"
#include "core.h"
#include "particle_system.h"
#include "physics_world.h"
#include "shape.h"
#include "solver_set.h"

#include "box2d/constants.h"
#include "box2d/math_functions.h"

#include <math.h>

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
static void b2ApplyParticleImpulseToBody( b2BodyState* state, float invMass, float invInertia, b2Vec2 center,
										  b2Vec2 point, b2Vec2 impulse, float maxLinearSpeed )
{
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

		// static pressure (M2)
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
		b2ApplyParticleImpulseToBody( ref->state, ref->invMass, ref->invInertia, ref->center, p, f, maxLinearSpeed );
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

// As LiquidFun SolveCollision, with the displacement relative to the body instead of LiquidFun's
// previous body transform. The particle is ray cast against the shape in the current body frame using
// dt * (v_particle - v_body(p)). On a hit the end position is the hit point carried along with the
// body plus a slop along the normal. The momentum lost by the particle is given to the body (deferred).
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

		b2QueryParticleCandidates( world, system, output, box );

		int candidateCount = output->candidates.count;
		if ( candidateCount == 0 )
		{
			continue;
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

				// A zero normal means the ray started inside the shape. LiquidFun reports no hit then.
				if ( output1.hit == false || ( output1.normal.x == 0.0f && output1.normal.y == 0.0f ) )
				{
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
			b2ApplyParticleImpulseToBody( state, bodySim->invMass, bodySim->invInertia, center, impulse->point,
										  impulse->impulse, maxLinearSpeed );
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
