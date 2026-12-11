// SPDX-FileCopyrightText: 2026 Erin Catto
// SPDX-License-Identifier: MIT

#pragma once

#include "box2d/box2d.h"

#ifdef __cplusplus
extern "C"
{
#endif

// Particle scenes modelled on the LiquidFun testbed. Shared by the samples app and the unit tests, so
// every scene can be stepped headlessly.
typedef enum ParticleSceneType
{
	e_particleDamBreak,
	e_particleFaucet,
	e_particleSoup,
	e_particleViscous,
	e_particlePowder,
	e_particleSurfaceTension,
	e_particleWaveMachine,
	e_particleBarrier,
	e_particleColorMixing,
	e_particlePointillism,
	e_particleStaticPressure,
	e_particleReactive,
	e_particleGum,
	e_particleSceneCount
} ParticleSceneType;

typedef struct ParticleScene
{
	ParticleSceneType type;
	b2WorldId worldId;
	b2ParticleSystemId systemId;
	b2BodyId bodyId;
	b2JointId jointId;
	float time;
	uint32_t random;
	int emitted;
} ParticleScene;

const char* GetParticleSceneName( ParticleSceneType type );

// Create the scene in an empty world
void CreateParticleScene( ParticleScene* scene, b2WorldId worldId, ParticleSceneType type );

// Call before each world step: emitters, motors
void UpdateParticleScene( ParticleScene* scene, float timeStep );

#ifdef __cplusplus
}
#endif
