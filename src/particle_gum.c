// SPDX-FileCopyrightText: 2026 Erin Catto
// SPDX-License-Identifier: MIT

#include "arena_allocator.h"
#include "body.h"
#include "core.h"
#include "particle_system.h"
#include "physics_world.h"

#include "box2d/math_functions.h"

#include <math.h>
#include <string.h>

// Gum and adhesion. Not LiquidFun features, see docs/particles_design.md (Gum and adhesion).
//
// Gum bonds are pairs (b2ParticlePair) in their own array, system->gumBonds, whose distance is the rest
// length. They are remapped with the pairs after every sort and compaction. A serial stage after the
// contact merge bonds touching gum particles (contacts come in strip order, so bonds are appended in a
// deterministic order). A serial stage after the spring stage solves the bonds as LiquidFun springs,
// lets their rest lengths creep toward the current length (plasticity) and removes the overstretched and
// stale bonds with an order preserving compaction. Bonds can stretch over several grid rows, so unlike
// contacts they have no strip locality and the stages are serial, like the spring and elastic stages.
//
// Adhesion is a per strip body contact stage with deferred body impulses, like viscous and damping.

static float b2GetGumGroupStrength( const b2World* world, int groupIndex )
{
	return groupIndex != B2_NULL_INDEX ? world->particleGroups.data[groupIndex].strength : 1.0f;
}

// Distance under which gum particles are bonded at group creation and join
float b2GetGumBondRange( const b2ParticleSystem* system )
{
	return b2ClampFloat( system->def.gumBondDistance, 0.0f, B2_PARTICLE_GUM_MAX_BOND_DISTANCE ) * system->diameter;
}

// Bond gum particles. The contacts must have indexA < indexB (their weight may be negative for the
// longer range of group creation). A filter restricts the bonds to a group or to two groups being joined
// (group creation and join); NULL bonds all gum contacts (step).
// A pair bonds if both particles are gum, closer than gumBondDistance diameters, not bonded yet and
// both have fewer than gumMaxBonds bonds. Contacts are visited in order, so the result is deterministic.
void b2CreateGumBonds( b2World* world, b2ParticleSystem* system, const b2ParticleConnectionFilter* filter,
					   int joinGroupB, const b2ParticleContact* contacts, int contactCount )
{
	int count = system->count;
	if ( contactCount == 0 || count == 0 )
	{
		return;
	}

	const uint32_t* flags = system->buffers.flags;
	const b2Vec2* positions = system->buffers.positions;
	const int* groupIndices = system->buffers.groupIndices;
	float diameter = system->diameter;
	float minRest = B2_PARTICLE_GUM_MIN_REST * diameter;
	float maxRest = B2_PARTICLE_GUM_MAX_REST * diameter;
	float minWeight = 1.0f - b2ClampFloat( system->def.gumBondDistance, 0.0f, B2_PARTICLE_GUM_MAX_BOND_DISTANCE );
	int maxBonds = system->def.gumMaxBonds;

	// Bond lists per particle, rebuilt from the bond array with a counting pass. The stride covers the
	// existing bonds (the cap may have been lowered) and the bonds a particle can still gain.
	int* bondCounts = b2StackAlloc( &world->stack, count * (int)sizeof( int ), "gum counts" );
	memset( bondCounts, 0, count * sizeof( int ) );
	int bondCount = system->gumBonds.count;
	const b2ParticlePair* bonds = system->gumBonds.data;
	int stride = maxBonds;
	for ( int k = 0; k < bondCount; ++k )
	{
		int a = bonds[k].indexA;
		int b = bonds[k].indexB;
		bondCounts[a] += 1;
		bondCounts[b] += 1;
		stride = b2MaxInt( stride, b2MaxInt( bondCounts[a], bondCounts[b] ) );
	}

	int* partners = b2StackAlloc( &world->stack, count * stride * (int)sizeof( int ), "gum partners" );
	memset( bondCounts, 0, count * sizeof( int ) );
	for ( int k = 0; k < bondCount; ++k )
	{
		int a = bonds[k].indexA;
		int b = bonds[k].indexB;
		partners[a * stride + bondCounts[a]++] = b;
		partners[b * stride + bondCounts[b]++] = a;
	}

	for ( int k = 0; k < contactCount; ++k )
	{
		const b2ParticleContact* contact = contacts + k;
		int a = contact->indexA;
		int b = contact->indexB;
		B2_ASSERT( a < b );

		if ( ( flags[a] & flags[b] & b2_gumParticle ) == 0 || ( contact->flags & b2_zombieParticle ) != 0 )
		{
			continue;
		}

		if ( contact->weight <= minWeight || bondCounts[a] >= maxBonds || bondCounts[b] >= maxBonds )
		{
			continue;
		}

		if ( filter != NULL && b2ShouldConnectParticles( system, *filter, a, b, joinGroupB ) == false )
		{
			continue;
		}

		const int* list = partners + a * stride;
		int listCount = bondCounts[a];
		bool bonded = false;
		for ( int j = 0; j < listCount; ++j )
		{
			if ( list[j] == b )
			{
				bonded = true;
				break;
			}
		}

		if ( bonded )
		{
			continue;
		}

		b2ParticlePair* bond = b2Array_Emplace( system->gumBonds );
		bond->indexA = a;
		bond->indexB = b;
		bond->flags = flags[a] | flags[b];
		bond->strength = b2MinFloat( b2GetGumGroupStrength( world, groupIndices[a] ),
									 b2GetGumGroupStrength( world, groupIndices[b] ) );
		bond->distance = b2ClampFloat( b2Distance( positions[a], positions[b] ), minRest, maxRest );

		partners[a * stride + bondCounts[a]++] = b;
		partners[b * stride + bondCounts[b]++] = a;
	}

	b2StackFree( &world->stack, partners );
	b2StackFree( &world->stack, bondCounts );
}

// Serial: bond the gum particles that touch. Runs after the contact merge.
void b2ParticleGumBondStage( b2ParticleSystem* system, b2ParticleStepContext* context, int stripStart, int stripEnd,
							 int workerIndex )
{
	B2_UNUSED( stripStart, stripEnd, workerIndex );
	b2CreateGumBonds( context->world, system, NULL, B2_NULL_INDEX, system->contacts.data, system->contacts.count );
}

// Serial: solve the gum bonds as LiquidFun SolveSpring with the rest length as the spring length. The
// rest length creeps toward the current length (plasticity). Bonds that are overstretched, or whose
// particles are no longer both gum, are removed, preserving the order of the others.
void b2ParticleGumStage( b2ParticleSystem* system, b2ParticleStepContext* context, int stripStart, int stripEnd,
						 int workerIndex )
{
	B2_UNUSED( stripStart, stripEnd, workerIndex );

	float dt = context->dt;
	float gumStrength = context->inv_dt * system->def.gumStrength;
	float breakStretch = system->def.gumBreakStretch;
	float creep = b2ClampFloat( system->def.gumPlasticity * dt, 0.0f, 1.0f );
	float minRest = B2_PARTICLE_GUM_MIN_REST * system->diameter;
	float maxRest = B2_PARTICLE_GUM_MAX_REST * system->diameter;
	const b2Vec2* positions = system->buffers.positions;
	const uint32_t* flags = system->buffers.flags;
	b2Vec2* velocities = system->buffers.velocities;
	b2ParticlePair* bonds = system->gumBonds.data;
	int bondCount = system->gumBonds.count;

	int write = 0;
	for ( int k = 0; k < bondCount; k++ )
	{
		b2ParticlePair bond = bonds[k];
		int a = bond.indexA;
		int b = bond.indexB;
		if ( ( flags[a] & flags[b] & b2_gumParticle ) == 0 )
		{
			continue;
		}

		b2Vec2 va = velocities[a];
		b2Vec2 vb = velocities[b];
		b2Vec2 pa = b2MulAdd( positions[a], dt, va );
		b2Vec2 pb = b2MulAdd( positions[b], dt, vb );
		b2Vec2 d = b2Sub( pb, pa );
		float r1 = b2Length( d );
		if ( r1 > breakStretch * bond.distance )
		{
			continue;
		}

		// Plastic creep of the strain beyond the yield strain
		float r0 = bond.distance;
		float excess = r1 - r0;
		float yield = B2_PARTICLE_GUM_YIELD * r0;
		if ( excess > yield )
		{
			r0 = b2MinFloat( r0 + creep * ( excess - yield ), maxRest );
		}
		else if ( excess < -yield )
		{
			r0 = b2MaxFloat( r0 + creep * ( excess + yield ), minRest );
		}
		bond.distance = r0;
		bonds[write++] = bond;

		if ( r1 == 0.0f )
		{
			continue;
		}

		float strength = gumStrength * bond.strength;
		b2Vec2 f = b2MulSV( strength * ( r0 - r1 ) / r1, d );
		velocities[a] = b2Sub( va, f );
		velocities[b] = b2Add( vb, f );
	}

	system->gumBonds.count = write;
}

// Velocity of a touched body at a point, zero for bodies that are not awake
static b2Vec2 b2GetAdhesionBodyVelocity( const b2ParticleBodyRef* ref, b2Vec2 point )
{
	if ( ref->state == NULL )
	{
		return b2Vec2_zero;
	}
	return b2Add( ref->state->linearVelocity, b2CrossSV( ref->state->angularVelocity, b2Sub( point, ref->center ) ) );
}

// Adhesion of adhesive particles to the shapes they touch. Per strip, the body impulse is deferred.
//
// The velocity change budget of a contact is adhesionStrength * dt, full while the particle touches the
// shape (weight >= 0.5, the center within one radius of the surface) and fading to zero at one diameter,
// plus the push the contact received in the body pressure stage of this iteration. That push scales
// with 1 / dt (LiquidFun's pressure), so without it the hold would weaken with more iterations; with it
// the peel-off force does not depend on the iteration count. Within the budget the contact removes the
// separating relative normal velocity and pulls a particle that does not touch the surface toward it;
// the sliding relative velocity is removed within the same budget. It never pushes the particle away.
// The impulse uses the effective mass of the contact, so a dynamic body gets the opposite impulse.
void b2ParticleAdhesionBodyStage( b2ParticleSystem* system, b2ParticleStepContext* context, int stripStart,
								  int stripEnd, int workerIndex )
{
	B2_UNUSED( workerIndex );

	float budget = context->dt * b2MaxFloat( 0.0f, system->def.adhesionStrength );

	// To recompute the push of b2ParticlePressureBodyStage. The accumulations are unchanged since.
	float criticalVelocity = system->diameter * context->inv_dt;
	float pressurePerWeight = system->def.pressureStrength * system->def.density * criticalVelocity * criticalVelocity;
	float velocityPerPressure = context->dt / ( system->def.density * system->diameter );
	const float* accumulations = system->accumulations;
	float radius = 0.5f * system->diameter;
	float diameter = system->diameter;
	float pullRate = 0.5f * context->inv_dt;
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
			if ( ( flags[a] & ( b2_adhesiveParticle | b2_wallParticle ) ) != b2_adhesiveParticle )
			{
				impulses[k] = b2Vec2_zero;
				continue;
			}

			float w = contact->weight;
			float m = contact->mass;
			b2Vec2 n = contact->normal;
			b2Vec2 p = positions[a];
			float repulsion = velocityPerPressure * w * ( accumulations[a] + pressurePerWeight * w );
			float limit = budget * b2MinFloat( 1.0f, 2.0f * w ) + b2MaxFloat( 0.0f, repulsion );

			// Relative velocity of the particle, normal component positive toward the shape
			b2Vec2 v = b2Sub( velocities[a], b2GetAdhesionBodyVelocity( bodyRefs + bodyContactRefs[k], p ) );
			float vn = b2Dot( v, n );
			b2Vec2 vt = b2MulSub( v, vn, n );

			// Approach speed that closes the gap to the surface, zero once the particle touches it
			float gap = ( 1.0f - w ) * diameter - radius;
			float targetSpeed = gap > 0.0f ? pullRate * gap : 0.0f;
			float dvn = b2ClampFloat( targetSpeed - vn, 0.0f, limit );

			float speed = b2Length( vt );
			float tangentScale = speed > limit ? limit / speed : 1.0f;
			b2Vec2 dv = b2MulSub( b2MulSV( dvn, n ), tangentScale, vt );

			b2Vec2 f = b2MulSV( m, dv );
			velocities[a] = b2MulAdd( velocities[a], invMass, f );
			impulses[k] = b2Neg( f );
		}
	}
}
