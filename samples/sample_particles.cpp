// SPDX-FileCopyrightText: 2026 Erin Catto
// SPDX-License-Identifier: MIT

#include "draw.h"
#include "particle_scenes.h"
#include "sample.h"

#include "box2d/box2d.h"
#include "box2d/math_functions.h"
#include "box2d/particle.h"

#include <GLFW/glfw3.h>
#include <imgui.h>

// Particle samples modelled on the LiquidFun testbed. The scenes live in shared/particle_scenes.c so
// the unit tests can step them headlessly.
//
// Shift + left mouse destroys the particles under the cursor.
class ParticleSample : public Sample
{
public:
	ParticleSample( SampleContext* context, ParticleSceneType type, b2Vec2 cameraCenter, float zoom )
		: Sample( context )
	{
		if ( m_context->restart == false )
		{
			m_context->camera.center = { cameraCenter.x, cameraCenter.y };
			m_context->camera.zoom = zoom;
		}

		CreateParticleScene( &m_scene, m_worldId, type );
	}

	void Step() override
	{
		if ( m_context->pause == false || m_context->singleStep > 0 )
		{
			float timeStep = m_context->hertz > 0.0f ? 1.0f / m_context->hertz : 0.0f;
			UpdateParticleScene( &m_scene, timeStep );
		}

		Sample::Step();

		b2ParticleSystemId systemId = m_scene.systemId;

		// Gum bonds as strings
		int bondCount = b2ParticleSystem_GetGumBondCount( systemId );
		if ( m_drawBonds && bondCount > 0 )
		{
			const b2ParticlePair* bonds = b2ParticleSystem_GetGumBonds( systemId );
			const b2Vec2* positions = b2ParticleSystem_GetPositions( systemId );
			b2Pos origin = b2ParticleSystem_GetOrigin( systemId );
			for ( int i = 0; i < bondCount; ++i )
			{
				b2Pos p1 = b2OffsetPos( origin, positions[bonds[i].indexA] );
				b2Pos p2 = b2OffsetPos( origin, positions[bonds[i].indexB] );
				DrawLine( m_context->draw, p1, p2, b2_colorHotPink );
			}
		}

		DrawScreenTextLine(
			"particles %d, groups %d, pairs %d, triads %d, contacts %d, body contacts %d",
			b2ParticleSystem_GetParticleCount( systemId ), b2ParticleSystem_GetParticleGroupCount( systemId ),
			b2ParticleSystem_GetPairCount( systemId ), b2ParticleSystem_GetTriadCount( systemId ),
			b2ParticleSystem_GetContactCount( systemId ), b2ParticleSystem_GetBodyContactCount( systemId ) );
		if ( bondCount > 0 )
		{
			DrawScreenTextLine( "gum bonds %d", bondCount );
		}
		DrawScreenTextLine( "shift + left mouse: destroy particles" );
	}

	bool DrawControls() override
	{
		b2ParticleSystemId systemId = m_scene.systemId;
		int iterations = b2ParticleSystem_GetIterationCount( systemId );
		if ( ImGui::SliderInt( "Iterations", &iterations, 1, 8 ) )
		{
			b2ParticleSystem_SetIterationCount( systemId, iterations );
		}

		bool strict = b2ParticleSystem_GetStrictContactCheck( systemId );
		if ( ImGui::Checkbox( "Strict contacts", &strict ) )
		{
			b2ParticleSystem_SetStrictContactCheck( systemId, strict );
		}

		if ( m_scene.type == e_particleGum )
		{
			ImGui::Checkbox( "Draw bonds", &m_drawBonds );

			float value = b2ParticleSystem_GetGumStrength( systemId );
			if ( ImGui::SliderFloat( "Gum strength", &value, 0.0f, 0.5f, "%.2f" ) )
			{
				b2ParticleSystem_SetGumStrength( systemId, value );
			}

			value = b2ParticleSystem_GetGumBreakStretch( systemId );
			if ( ImGui::SliderFloat( "Break stretch", &value, 1.2f, 5.0f, "%.1f" ) )
			{
				b2ParticleSystem_SetGumBreakStretch( systemId, value );
			}

			value = b2ParticleSystem_GetGumPlasticity( systemId );
			if ( ImGui::SliderFloat( "Plasticity", &value, 0.0f, 10.0f, "%.1f" ) )
			{
				b2ParticleSystem_SetGumPlasticity( systemId, value );
			}

			value = b2ParticleSystem_GetAdhesionStrength( systemId );
			if ( ImGui::SliderFloat( "Adhesion", &value, 0.0f, 1000.0f, "%.0f" ) )
			{
				b2ParticleSystem_SetAdhesionStrength( systemId, value );
			}

			if ( ImGui::Button( "Throw gum" ) )
			{
				b2Vec2 center = b2Vec2_zero;
				b2ParticleGroupDef groupDef = b2DefaultParticleGroupDef();
				groupDef.shape = b2MakeProxy( &center, 1, 0.2f );
				groupDef.position = { -0.5f, 2.0f };
				groupDef.linearVelocity = { -3.0f, 2.5f };
				groupDef.flags = b2_gumParticle | b2_adhesiveParticle;
				groupDef.color = { 235, 90, 170, 255 };
				b2CreateParticleGroup( systemId, &groupDef );
			}
		}

		bool paused = b2ParticleSystem_IsPaused( systemId );
		if ( ImGui::Checkbox( "Pause particles", &paused ) )
		{
			b2ParticleSystem_SetPaused( systemId, paused );
		}

		if ( ImGui::Button( "Drop elastic box" ) )
		{
			b2Polygon box = b2MakeBox( 0.25f, 0.25f );
			b2ParticleGroupDef groupDef = b2DefaultParticleGroupDef();
			groupDef.shape = b2MakeProxy( box.vertices, box.count, 0.0f );
			groupDef.position = { 0.0f, 3.4f };
			groupDef.flags = b2_elasticParticle;
			groupDef.color = { 60, 220, 60, 255 };
			b2CreateParticleGroup( systemId, &groupDef );
		}

		if ( ImGui::Button( "Drop rigid ball" ) )
		{
			b2Vec2 center = b2Vec2_zero;
			b2ParticleGroupDef groupDef = b2DefaultParticleGroupDef();
			groupDef.shape = b2MakeProxy( &center, 1, 0.25f );
			groupDef.position = { 0.5f, 3.4f };
			groupDef.groupFlags = b2_rigidParticleGroup | b2_solidParticleGroup;
			groupDef.color = { 230, 60, 60, 255 };
			b2CreateParticleGroup( systemId, &groupDef );
		}

		return true;
	}

	void MouseDown( b2Pos p, int button, int mod ) override
	{
		if ( button == GLFW_MOUSE_BUTTON_1 && ( mod & GLFW_MOD_SHIFT ) )
		{
			b2ParticleSystemId systemId = m_scene.systemId;
			b2Vec2 center = b2Vec2_zero;
			b2ShapeProxy circle = b2MakeProxy( &center, 1, 0.3f );
			b2Vec2 local = b2SubPos( p, b2ParticleSystem_GetOrigin( systemId ) );
			b2Transform transform = { local, b2Rot_identity };
			b2ParticleSystem_DestroyParticlesInShape( systemId, &circle, transform );
			return;
		}

		Sample::MouseDown( p, button, mod );
	}

	ParticleScene m_scene;
	bool m_drawBonds = true;
};

#define PARTICLE_SAMPLE( CLASS, TYPE, X, Y, ZOOM )                                                                     \
	class CLASS : public ParticleSample                                                                                \
	{                                                                                                                  \
	public:                                                                                                            \
		explicit CLASS( SampleContext* context )                                                                       \
			: ParticleSample( context, TYPE, { X, Y }, ZOOM )                                                          \
		{                                                                                                              \
		}                                                                                                              \
		static Sample* Create( SampleContext* context )                                                                \
		{                                                                                                              \
			return new CLASS( context );                                                                               \
		}                                                                                                              \
	};                                                                                                                 \
	static int s_register##CLASS = RegisterSample( "Particles", GetParticleSceneName( TYPE ), CLASS::Create );

PARTICLE_SAMPLE( ParticleDamBreak, e_particleDamBreak, 0.0f, 2.0f, 2.6f )
PARTICLE_SAMPLE( ParticleFaucet, e_particleFaucet, 0.0f, 2.0f, 2.6f )
PARTICLE_SAMPLE( ParticleSoup, e_particleSoup, 0.0f, 2.0f, 3.0f )
PARTICLE_SAMPLE( ParticleViscous, e_particleViscous, 0.0f, 2.0f, 2.6f )
PARTICLE_SAMPLE( ParticlePowder, e_particlePowder, 0.0f, 2.0f, 2.6f )
PARTICLE_SAMPLE( ParticleSurfaceTension, e_particleSurfaceTension, 0.0f, 2.0f, 2.6f )
PARTICLE_SAMPLE( ParticleWaveMachine, e_particleWaveMachine, 0.0f, 1.0f, 2.6f )
PARTICLE_SAMPLE( ParticleBarrier, e_particleBarrier, 0.0f, 1.5f, 2.4f )
PARTICLE_SAMPLE( ParticleColorMixing, e_particleColorMixing, 0.0f, 1.5f, 2.4f )
PARTICLE_SAMPLE( ParticlePointillism, e_particlePointillism, 0.0f, 2.0f, 3.0f )
PARTICLE_SAMPLE( ParticleStaticPressure, e_particleStaticPressure, 0.0f, 2.0f, 2.6f )
PARTICLE_SAMPLE( ParticleReactive, e_particleReactive, 0.0f, 2.0f, 2.6f )
PARTICLE_SAMPLE( ParticleGum, e_particleGum, 0.0f, 2.0f, 3.2f )
