# Particles (LiquidFun for Box2D v3) — design

This branch re-introduces LiquidFun's particle simulation (fluids, soft bodies, powders) on top of
Box2D v3. It is a re-imagining rather than a port: the numerical model of each LiquidFun pass is kept,
but data layout, threading, SIMD and API follow v3 idioms.

Reference implementation (C++, Box2D 2.4 era): `/Users/birch/git/box2d-wasm/box2d`, branch
`liquidfun-rebase`, files `src/particle/*` and `include/box2d/b2_particle*.h`, `b2_voronoi_diagram.h`.
When this document says "as LF", copy the maths of the named LF function exactly.

## 1. Principles

1. **Rebase-friendly fork.** Upstream moves fast. Everything lives in new files; touch points in
   upstream files are small, additive and listed in §9. Never reformat upstream code.
2. **v3 idioms.** C17, no callbacks during the step, opaque generational ids, `b2Default*Def()` +
   `internalValue` cookie, `b2Array`, world lock checks, SPDX headers, `.clang-format`, naming
   `b2CreateX` / `b2DestroyX` / `b2X_Verb` (this also lets the box2cpp generator pick the API up).
3. **Deterministic across worker counts.** Like v3 rigid bodies: the same inputs give bit-identical
   results for any `workerCount`. Work partitioning therefore depends only on particle layout
   (strips, §4), never on worker count, and all floating-point reductions run in a fixed order.
4. **Data-oriented.** Particles are physically re-sorted in grid order every iteration, so
   neighbours are adjacent in memory. This one decision is what makes SIMD contact finding
   gather-free, makes threading conflict-free via strip colouring, and replaces LF's proxy buffer.
5. **Single precision particles, large-world aware.** Particle state is `float`, relative to a
   per-system `b2Pos origin`. Bodies are brought into the system frame with
   `b2ToRelativeTransform( bodyTransform, system->origin )`.

## 2. Public API (`include/box2d/particle.h`, included from `box2d.h`)

Ids (same layout as `b2ShapeId`): `b2ParticleSystemId`, `b2ParticleGroupId`, plus
`b2_nullParticleSystemId` etc, `B2_IS_NULL` compatible. Systems and groups live in world-level
arrays with id pools (`world->particleSystems`, `world->particleGroups`); a group stores its system index.

Flags keep LF names and values: `b2ParticleFlag` (`b2_waterParticle = 0`, `b2_zombieParticle`,
`b2_wallParticle`, `b2_springParticle`, `b2_elasticParticle`, `b2_viscousParticle`,
`b2_powderParticle`, `b2_tensileParticle`, `b2_colorMixingParticle`, `b2_barrierParticle`,
`b2_staticPressureParticle`, `b2_reactiveParticle`, `b2_repulsiveParticle`, …) and
`b2ParticleGroupFlag` (`b2_solidParticleGroup`, `b2_rigidParticleGroup`,
`b2_particleGroupCanBeEmpty`). LF's listener/filter flags are dropped (see §8).

```c
typedef struct b2ParticleColor { uint8_t r, g, b, a; } b2ParticleColor;

typedef struct b2ParticleSystemDef {
    b2Pos origin;              // particle coordinates are relative to this
    float radius;              // LF defaults for all tuning values below
    float density, gravityScale;
    float pressureStrength, dampingStrength, elasticStrength, springStrength, viscousStrength;
    float surfaceTensionPressureStrength, surfaceTensionNormalStrength;
    float repulsiveStrength, powderStrength, ejectionStrength;
    float staticPressureStrength, staticPressureRelaxation; int staticPressureIterations;
    float colorMixingStrength;
    float lifetimeGranularity; bool destroyByAge; int maxCount;
    bool strictContactCheck;
    int iterationCount;        // NEW: particle iterations per world step (LF's particleIterations), default 1
    b2Filter filter;           // NEW: filters particle-vs-shape interaction, default b2DefaultFilter()
    void* userData;
    int internalValue;
} b2ParticleSystemDef;

typedef struct b2ParticleDef { uint32_t flags; b2Vec2 position, velocity; b2ParticleColor color;
    float lifetime; void* userData; b2ParticleGroupId groupId; } b2ParticleDef;

typedef struct b2ParticleGroupDef {
    uint32_t flags, groupFlags;
    b2Vec2 position; b2Rot rotation; b2Vec2 linearVelocity; float angularVelocity;
    b2ParticleColor color; float strength;
    b2ShapeProxy shape;                 // convex region to fill (count == 0: none). Circle = 1 point + radius, etc.
    float stride;                       // 0 = LF default (0.75 * diameter)
    const b2Vec2* positions; int positionCount;  // explicit particles, optional
    float lifetime; void* userData;
    b2ParticleGroupId groupId;          // join into an existing group, optional
    int internalValue;
} b2ParticleGroupDef;

typedef struct b2ParticleContact { int indexA, indexB; uint32_t flags; float weight; b2Vec2 normal; } b2ParticleContact;
typedef struct b2ParticleBodyContact { int particleIndex; b2ShapeId shapeId; float weight; b2Vec2 normal; float mass; } b2ParticleBodyContact;
```

Functions (mirror LF's `b2ParticleSystem` / `b2ParticleGroup` surface; this list matches
`include/box2d/particle.h` after M2):

- System: `b2DefaultParticleSystemDef`, `b2DefaultParticleDef`, `b2DefaultParticleGroupDef`,
  `b2CreateParticleSystem( worldId, &def )`, `b2DestroyParticleSystem`, `b2ParticleSystem_IsValid`,
  `_GetWorld`, `_GetOrigin`, `_Set/IsPaused`, `_Set/GetUserData`, `_Set/GetFilter`,
  `_Set/GetIterationCount`, `_Set/GetMaxParticleCount`, `b2CalculateParticleIterations`.
- Tuning (`_Set/Get` each): `Radius`, `Density`, `GravityScale`, `PressureStrength`, `DampingStrength`,
  `ElasticStrength`, `SpringStrength`, `ViscousStrength`, `SurfaceTensionPressureStrength`,
  `SurfaceTensionNormalStrength`, `RepulsiveStrength`, `PowderStrength`, `EjectionStrength`,
  `StaticPressureStrength`, `StaticPressureRelaxation`, `StaticPressureIterations`,
  `ColorMixingStrength`, `StrictContactCheck`, `DestructionByAge`. Setters respect the world lock.
- Particles: `b2ParticleSystem_CreateParticle( systemId, &def ) -> int` (current index),
  `_DestroyParticle( systemId, index )` (sets zombie flag, removed in the next step),
  `_DestroyOldestParticle( systemId, index )`, `_DestroyParticlesInShape( systemId, const b2ShapeProxy*,
  b2Transform ) -> int`, `_GetParticleCount`, `_Set/GetParticleFlags`, `_GetParticleGroup`,
  `_Get/SetParticlePosition`, `_Get/SetParticleVelocity`, `_Set/GetParticleLifetime`,
  `_GetExpirationTimes`, `_GetIndicesByExpirationTime`, `_ExpirationTimeToLifetime`,
  `_GetAllParticleFlags`, `_GetAllGroupFlags`, `_ApplyForce`, `_ApplyForceRange`,
  `_ApplyLinearImpulse`, `_ApplyLinearImpulseRange`, `_ComputeAABB`, `_ComputeCollisionEnergy`.
- Buffers: `const b2Vec2* _GetPositions`, `const b2Vec2* _GetVelocities`, `b2Vec2* _GetMutablePositions`,
  `b2Vec2* _GetMutableVelocities`, `b2ParticleColor* _GetColors`, `const uint32_t* _GetFlags`,
  `const float* _GetWeights`, `void** _GetParticleUserData`, `const int* _GetGroupIndices`,
  `_GetContacts` / `_GetBodyContacts` / `_GetPairs` / `_GetTriads` + counts.
  **Buffer pointers and particle indices are invalidated by `b2World_Step` and by particle
  creation/destruction** (particles are re-sorted). This is the main behavioural difference from LF.
- Stable references (replaces LF `b2ParticleHandle`): `b2ParticleSystem_GetParticleHandle( systemId, index ) -> int`
  (lazily allocates a slot), `_GetParticleIndex( systemId, handle ) -> int` (`B2_NULL_INDEX` once the
  particle is destroyed), `_ReleaseParticleHandle`. Per-particle `userData` is also carried through sorts.
- Queries: `b2ParticleSystem_OverlapAABB( systemId, aabb, fcn, ctx )`,
  `_OverlapShape( systemId, proxy, xf, fcn, ctx )` (particle centers inside the shape),
  `_CastRay( systemId, origin, translation, fcn, ctx )` (as LF `RayCast`). Callbacks
  `b2ParticleQueryFcn( int index, void* ctx ) -> bool` and
  `b2ParticleCastResultFcn( int index, b2Vec2 point, b2Vec2 normal, float fraction, void* ctx ) -> float`.
- Groups: `b2CreateParticleGroup( systemId, &def )`, `b2DestroyParticleGroup` (destroys its particles),
  `b2JoinParticleGroups( a, b )`, `b2SplitParticleGroup( g )`, `b2ParticleSystem_GetParticleGroupCount`,
  `_GetParticleGroups( ids, capacity )`, `b2ParticleGroup_IsValid`, `_GetParticleSystem`,
  `_GetParticleCount`, `_GetMass`, `_GetInertia`, `_GetCenter`, `_GetLinearVelocity`,
  `_GetAngularVelocity`, `_GetLinearVelocityFromPoint`, `_GetTransform`, `_ApplyForce`,
  `_ApplyLinearImpulse`, `_Get/SetFlags`, `_Get/SetUserData`, `_GetAllParticleFlags`, `_DestroyParticles`.
- Debug draw: new optional `DrawParticlesFcn( const b2Vec2* centers, b2Pos origin, float radius,
  const b2ParticleColor* colors, int count, void* context )` + `bool drawParticles` on `b2DebugDraw`
  (falls back to `DrawPointFcn` per particle when NULL).

All mutating functions assert/early-out on `world->locked` like the rest of v3. Recording/replay and
snapshots do not cover particles yet (documented limitation).

## 3. Data layout (`src/particle_system.h`)

Per system, structure-of-arrays, all sized to a shared `capacity`:

| persistent (permuted by the sort)                         | transient (rebuilt each iteration)        |
|-----------------------------------------------------------|-------------------------------------------|
| `positions`, `velocities`, `forces` (`b2Vec2`)            | `keys` (`uint32_t` grid key)              |
| `flags` (`uint32_t`), `colors`, `userData`, `groupIndices`| `weights`, `accumulation`, `accumulation2`|
| lazily allocated: `staticPressures`, `depths`,            | `bodyImpulses` scratch                    |
| `expirationTimes`, `handleSlots`                          |                                           |

Persistent buffers are double-buffered (front/back); the sort gathers front→back with the
permutation and swaps. Pairs (`b2ParticlePair`) and triads (`b2ParticleTriad`) are persistent
`b2Array`s holding particle indices; they and the handle table are remapped after every permutation
and after zombie compaction. Groups are **not** contiguous index ranges (unlike LF): membership is
`groupIndices[i]`; group aggregates (mass, centre, velocity, inertia) are computed by one ordered
pass over all particles. Anything in LF that iterates `group->m_firstIndex..m_lastIndex` becomes a
scan filtered on `groupIndices`.

Step-temporary memory comes from the world arena, used only by serial stages on the orchestrator
(nothing else in the world runs during the particle phase, see the M3 notes). Per-strip output
arrays (contacts, body contacts, candidate shapes) are heap `b2Array`s owned by the system and reused
across steps, because arena allocators are not thread-safe.

## 4. Spatial sort and strips (`src/particle_sort.c`)

Each iteration, after zombie removal:

1. Compute the particle AABB. Cell size = particle diameter. Choose the **major axis** = the axis
   with more cells. `key = major << minorBits | (minor + 1)` where `minorBits` is just large enough
   for `minorCells + 2` and major is clamped to the remaining bits (clamping is monotone, so it only
   adds candidates, never loses contacts). Choosing the longer axis as major maximises the number
   of rows, which maximises parallelism and shortens rows.
2. If keys are already non-decreasing, skip the sort. Otherwise stable LSD radix sort of
   (key, index), skipping constant digits; gather persistent buffers through the permutation
   (parallel over index ranges); remap pairs, triads and handles.
3. Build the **row table** (start index of each non-empty major coordinate) and the **strips**:
   consecutive whole rows grouped until a strip holds at least `B2_PARTICLE_STRIP_TARGET`
   particles (tunable constant, 256 since the M2/M3 merge, 1024 before). A strip never splits a row.

Invariant: a contact (a, b) with a < b has b in the same row as a or in the next row. Hence a
contact owned by strip *s* (the strip of a) touches only particles of strips *s* and *s + 1*.
**Even strips can be processed concurrently, then odd strips**, with scatter writes to both
particles and no locks. Order of evaluation is fixed by the layout ⇒ deterministic.

## 5. Step integration (`src/particle_step.c`)

A new phase `b2_stepParticles` runs first in the step state machine (`b2AdvanceStep` in
`physics_world.c`): `b2_stepBegin → b2_stepParticles → (existing) b2_stepCrossPairs …`. This
matches LF ordering (particles are solved before rigid bodies; impulses they apply to bodies are
integrated by the rigid solve of the same step). The broad-phase trees are quiescent here (the
deferred tree rebuild is launched later), so parallel read-only tree queries are safe. New task type
`b2_taskParticles`, new `b2Profile.particles`.

The particle step is driven by a **stage table**:

```c
typedef enum { b2_particleStageSerial, b2_particleStagePerStrip, b2_particleStageColored } b2ParticleStageKind;
typedef void b2ParticleStageFcn( b2ParticleSystem* system, b2ParticleStepContext* context,
                                 int stripStart, int stripEnd, int workerIndex );
typedef struct { const char* name; b2ParticleStageKind kind; b2ParticleStageFcn* fcn;
                 uint32_t particleFlags, groupFlags; /* run only if any present; 0 = always */
                 uint32_t conditions; /* system state: forces, contacts, body contacts, ... */ } b2ParticleStage;
```

`bool b2AdvanceParticles( world )` (called by the step state machine on the main thread) stages
**one task batch per particle system and step**: `min( workerCount, count /
B2_PARTICLE_PARTICLES_PER_TASK )` persistent tasks (at least one) that together run every iteration
and every stage of the system. It returns true when it staged a batch and false when all systems are
done; the next call finishes the previous system (`b2EndParticleSystem`: clear forces, bump the stamp)
on the main thread. The task count per step is therefore independent of the number of stages and
iterations (hosts such as the WASM enkiTS glue have a per step task budget).

Inside the batch the first task to arrive becomes the **orchestrator** (CAS, as `solver.c`) and walks the
stage table for every iteration. Serial stages run on the orchestrator, on whatever thread it is, with
its `workerIndex`, while the other tasks of the batch wait. A `PerStrip` stage, each colour of a
`Colored` stage (even strips, then odd strips), and each `b2ParticleParallelFor` loop called from a
serial stage become a *slot* that the orchestrator publishes through an atomic sequence number; all
tasks claim blocks of the slot (CAS on per block stamps) and the orchestrator waits until every block is
done before it continues. Details and the safety argument are in the M3 notes. Adding a solver pass =
writing one function + one table row.

Per-iteration stage order (LF `b2ParticleSystem::Solve` order, `dt = stepDt / iterationCount`):

| stage | kind | notes |
|---|---|---|
| lifetimes (first iteration only), zombie removal + compaction | serial | as LF `SolveLifetimes`, `SolveZombie`; removes empty groups, remaps pairs/triads/handles |
| sort + rows + strips | serial with parallel loops | §4 |
| find contacts | per-strip, then serial concat | §6 |
| find body contacts | per-strip, then serial concat + wake bodies | §7 |
| strict contact check | per-strip, before the concat | as LF `RemoveSpuriousBodyContacts`, when `strictContactCheck` |
| compute weights | colored (+ body contacts per-strip) | |
| depth (`needsUpdateDepth` groups) | serial | as LF `ComputeDepth` |
| reactive pairs/triads | serial | as LF |
| gum bonds | serial | not LF: bond touching gum particles, see Gum and adhesion |
| force | per-strip | `v += dt * invMass * f` |
| pending forces | serial | forces added during the previous iteration (barrier), as LF `SolveForce` |
| viscous (+ body contacts per-strip), repulsive, powder, tensile (clear per-strip + 2 colored passes), solid, colour mixing | colored | as LF |
| gravity | per-strip | world gravity × `gravityScale` |
| static pressure | per-strip × min(8, `staticPressureIterations`) + serial rest | as LF, Jacobi double buffer, see notes |
| pressure | per-strip (accumulate limits) + colored (apply) + body contacts per-strip | as LF |
| damping, extra damping | colored + body contacts per-strip | Gauss-Seidel inside strip order |
| elastic, spring | serial | pairs/triads have no spatial locality |
| gum | serial | not LF: gum bond springs, plasticity, breaking |
| adhesion | per-strip + serial apply | not LF: adhesive particles stick to shapes |
| limit velocity | per-strip | |
| rigid statistics, rigid damping, barrier | serial | |
| collision | per-strip | §7 |
| rigid | serial per group + per-strip apply | |
| wall | per-strip | |
| integrate positions | per-strip | `p += dt * v` |

After the last iteration: clear `forces`. "per-strip" stages write only to their own strip's particles.

## 6. Particle contacts and SIMD (`src/particle_contact.c`)

For each particle a in a strip, candidates are two **contiguous runs** in the sorted arrays:
the rest of a's cell and the next cell in the same row; and cells minor−1..minor+1 of the next row
(found with a cursor that advances monotonically along the next row, as LF). A single kernel tests
a against a run:

```c
int b2ParticleContactRun( const b2Vec2* positions, const uint32_t* flags, int a, int runStart, int runEnd,
                          float diameter, b2ParticleContact* out );
```

The wide version loads W consecutive `b2Vec2`s (de-interleaving x/y), computes `d² < diameter²` as a
mask, and for hit lanes `weight = 1 − d / diameter`, `normal = d⃗ / d` (zero when coincident). No
gathers. This replaces LF's `b2_particle_assembly.neon.s` (`CalculateTags_Simd`,
`FindContactsFromChecks_Simd`), which had to gather candidate pairs first. Implement with a small
private `particle_simd.h` giving SSE2 (also covers WASM SIMD via Emscripten's `-msse2`), NEON and
scalar paths selected by the existing `B2_SIMD_*` macros in `core.h`; AVX2 optional. Scalar and SIMD
paths must produce identical contacts in identical order (compute weight/normal with the same
scalar formula on hit lanes if needed). Key computation (§4.1) should be written so it vectorises.

Each strip appends to its own contact array; a serial pass prefix-sums strip counts and copies into
one contiguous `contacts` array, recording `[contactStart, contactEnd)` per strip. `strictContactCheck`
and LF's contact filters/listeners: see §8.

## 7. Coupling with rigid bodies

**Body contacts** (LF `UpdateBodyContacts`): per strip, query the three broad-phase trees with the
strip's particle AABB (inflated by the diameter, in world coordinates; mirror what
`b2World_OverlapAABB` does for `b2Pos`), using `system->filter` against shape filters and skipping
sensor shapes. For each candidate shape and each strip particle inside the shape's AABB, compute
distance and normal with a new internal `b2ParticleShapeDistance( shape, transform, point )`
(circle, capsule, segment, chain segment, polygon incl. radius — port LF's per-shape
`ComputeDistance`). If `d < diameter`: weight `1 − d/diameter`, normal `−n`, effective mass as LF.
Per-strip arrays, serial concat (sorted by particle index), per-strip `[start, end)` ranges.

**Impulses on bodies.** Tasks never write to bodies. A body-contact stage writes an impulse per body
contact into a scratch array; a serial follow-up applies them in contact order to
`b2BodyState.linearVelocity / angularVelocity` (same maths as `b2Body_ApplyLinearImpulse`). Stages
read body velocities as they were at the start of the stage. Bodies touched by particles are woken
in the serial section after body-contact generation (LF semantics: `wake = true`); structural
changes to solver sets happen only there, so body sim/state pointers are stable during tasks.
Static/sleeping bodies have zero velocity and infinite mass for the purposes of a stage.

**Collision** (LF `SolveCollision`): per strip, query shapes overlapping the swept strip AABB. For
each particle, ray-cast in the body's frame using the *relative* displacement
`dt * ( v_particle − v_body(p) )` with `b2RayCastShape`. On hit at fraction f with normal n the
particle's end position is the hit point carried along with the body plus `B2_LINEAR_SLOP * n`;
set `v = ( end − p ) / dt` and record impulse `mass * ( v_old − v_new )` on the body (deferred as
above). This replaces LF's `m_xf0` previous-transform trick, which v3 has no equivalent state for.

Bodies do not move during the particle phase; the collision stage *predicts* their motion over the
step. As implemented (after particles leaked through the floor of the jointed dynamic box of the wave
machine):

- **Velocity before the particle phase.** `v_body` is the velocity the body had before any particle
  stage of this world step pushed it, i.e. the velocity realised by the last rigid solve (the analogue
  of LF's `m_xf0 → m_xf`). The serial stages that change body velocities (deferred body impulses,
  collision impulses, rigid damping) call `b2RecordParticleBodyVelocity` first, which keeps the
  velocity of the first push per body and world step in a world level map (`bodySnapshots`, keyed by
  body id, reset in `b2BeginParticles`, so a second system also discounts the pushes of the first).
  The candidate query reads the snapshot (or the live state of untouched bodies); all other stages read
  the live body state (Gauss-Seidel as LF). Without this the weight of the fluid pushed the light box
  down within the particle step, the relative ray shrank or reversed, and particles sank into the floor.
- **Pose per iteration.** Particles hit in an iteration are carried along with the predicted motion,
  so iteration k ray-casts against the pose advanced by `k * dt` (center by `v`, rotation with
  `b2IntegrateRotation`; the shape bounds are recomputed). Otherwise, with several iterations, a
  body moving away from the fluid would leave carried particles behind its unmoved surface, and a
  fast paddle would overtake them.
- **Moving bodies in the query.** The kinematic and dynamic trees are queried with the strip box
  grown by `movingBodyMargin`, the largest distance a point of an awake body travels in the step
  (`dt * ( |v| + |ω| maxExtent )`, computed in `b2BeginParticles`), so a body moving into a strip is
  a candidate. The static tree uses the plain box.
- **Slop band.** A ray that misses but ends within `B2_LINEAR_SLOP` of the surface while approaching
  it gets its normal velocity corrected so it ends at the slop distance. LF let such particles come
  arbitrarily close, and any small error in the predicted motion then put them inside.
- **Shallow penetration.** A ray that starts inside a shape (LF ignores it, the particle then falls
  through) is resolved along the shape normal from `b2ParticleShapeDistance` to the slop distance, if
  the particle is less than a particle radius deep (deeper particles, e.g. created inside a body, are
  left alone as LF). The correction impulse goes to the body.

Leak counts (particles beyond the middle of a wall, worst step, before / after): wave machine with the
motor 381 / 0 and held still 155 / 0 (1 iteration, 300 steps; 0 / 0 with 3 iterations); a light cup of
water on the ground 83 / 0; a kinematic paddle (0.08 thick) sweeping still water at 6 m/s crossed by
5 / 0 particles with 1 iteration and 246 / 0 with 3 (1570 / 0 particle steps inside the paddle). Tests:
`ParticleWaveMachineTest`, `ParticleDynamicCupTest`, `ParticleKinematicPaddleTest`. Buoyancy is
unchanged: the floating box of the M1 fidelity check rests at 0.675 (1 iteration) and 1.039 (3
iterations), LF 0.679 and 1.036. The slop band also removes the slop sized bouncing of particles
resting on walls (a settled pool's maximum particle speed 0.30 → 0.04 m/s after 40 s).

Remaining limits: a body whose velocity changes a lot within the step (a hard impact) can still move
further than predicted, which the penetration rule only resolves up to a particle radius; thin shapes
in contact with each other (a paddle touching the floor) can push a penetrating particle out through
the wrong face; the prediction is linear in the velocity, so a body that accelerates hard during
the step is predicted with the error of a one step lag.

## 8. Deliberate deviations from LiquidFun

- Particle indices are unstable across steps (§2); handles or userData give identity.
- Groups are index sets, not ranges; `GetBufferIndex`/`ContainsParticle` style APIs are gone.
- No callbacks during the step. LF's `b2ContactListener` particle begin/end events,
  `b2ContactFilter` particle hooks, `b2DestructionListener` and `b2QueryCallback::ShouldQueryParticleSystem`
  are not ported. Users read the contact arrays after the step. (Future: v3-style event arrays.)
- A system-wide `b2Filter` is added for shape interaction; sensors ignore particles for now.
- User-supplied buffers (`SetPositionBuffer` etc.), `b2StackQueue`, `b2SlabAllocator`,
  `b2GrowableBuffer`, stuck-particle detection and `b2Stat` are dropped in favour of `b2Array`.
- Iterations are a system property, not a `b2World_Step` argument.
- Collision uses relative velocity instead of the previous body transform (§7).
- (M2) Split moves particles to new groups instead of cloning them; handles are only reused after
  release; pairs and triads keep sorted indices; barrier reactions use a pending-force list; queries use
  `b2ShapeProxy` regions and v3 style callbacks. See the M2 notes.

## 9. Touch points in upstream files (keep minimal)

`include/box2d/box2d.h` (include particle.h), `types.h` (`b2_taskParticles`, `b2Profile.particles`,
`b2DebugDraw` members, `b2Counters` particle counts), `src/physics_world.h/.c` (arrays, id pools,
creation/destruction, `b2_stepParticles` in `b2AdvanceStep` and the `b2World_Step` driver switch,
`b2World_Draw`), `src/solver.h` (phase enum, a `b2ParticleStepContext` pointer/cursor in
`b2StepContext`), `src/CMakeLists.txt`, plus `test/`, `benchmark/`, `samples/` additions.

## 10. Milestones

- **M1 — architecture end to end.** API skeleton, buffers, create/destroy, zombie compaction,
  sort/rows/strips, contacts (scalar kernel), body contacts, stage-table driver with real task
  batches, stages: weights, force, gravity, pressure, damping, limit velocity, collision, wall,
  integrate. Simple groups (create from proxy/points, destroy, aggregates) without pairs/triads.
  Debug draw. Tests: lifecycle; particles in a closed box stay inside, finite, and settle;
  a dynamic box is pushed/floated by particles; **bitwise determinism for workerCount 1 vs 4**;
  no tunnelling through thin static walls. Benchmark scene (dam break, ≥ 50k particles).
- **M2 — full LF feature set.** viscous, repulsive, powder, tensile, static pressure, colour
  mixing, barrier, reactive, spring/elastic with pairs/triads (+ Voronoi port), solid/rigid groups,
  depth, lifetimes/destroy-by-age, join/split, handles, queries, ray cast, `DestroyParticlesInShape`.
  A sample per feature in `samples/sample_particles.cpp`; tests per feature.
- **M3 — performance.** SIMD contact kernel + key computation, parallel gather, tuning of
  `B2_PARTICLE_STRIP_TARGET`, fuse adjacent stages to cut batch count (or adopt the solver's
  persistent-worker stage loop from `solver.c` if batch dispatch overhead shows up in profiles).
  Report ms/step for 1/2/4/8 workers, SIMD on/off, native and WASM.
- **M4 — box2d3-wasm bindings.** box2cpp regeneration, embind glue incl. zero-copy typed-array
  views over particle buffers, d.ts, debug draw, integration test, demo.

## Implementation notes

Notes from implementing M1, recording where the code deviates from or refines the sections above.

**Touch points (§9).** In addition to the listed files: `src/types.c` (one line, `drawParticles`
defaults to true in `b2DefaultDebugDraw`), and a small `b2TryGetWorld( int index )` helper in
`physics_world.c/.h` because `b2_worlds` is static and particle id validation must not assert on a
free world slot. `samples/sample_benchmark.cpp` gains a "Particle Dam" sample and `samples/sample.cpp`
a "Particles" debug draw menu item.

**Step cursor (§5).** `b2StepContext` is memset at the start of every step, so the coroutine cursor
(`b2ParticleStepContext`) lives in `b2World::particleStepContext`. `b2StepContext` only gains
`particleTicks`. The stage table rows have one extra field, `conditions`, gating on system state
(forces present, contacts present, body contacts present) so empty batches are not staged.

**API (§2).** `b2ParticleSystem_GetUserData/SetUserData` are the system user data (v3 idiom), so the
per-particle user data buffer is `b2ParticleSystem_GetParticleUserData`. `b2ParticleDef` also has
`internalValue` and `b2DefaultParticleDef()` (principle 2). `b2ParticleSystem_GetParticleGroup` and
`b2ParticleSystem_GetOrigin` were added. Range variants are `_ApplyForceRange` and
`_ApplyLinearImpulseRange`; `_ApplyForceRange` skips wall particles where LiquidFun asserts.

**Grid keys (§4).** Cell coordinates are computed in double and cells are aligned to multiples of the
diameter in the system frame (not to the AABB lower bound). Two particles closer than the diameter
then always land in cells at most one apart, so the contact finder is exact (a brute force test
checks this, including far from the origin and with clamping). Aligned cells also keep keys stable
from one iteration to the next. `minorBits` is at most 30 and both coordinates are clamped.

**Contact weight (§6).** The kernel uses `1 / sqrtf( d² )` where LiquidFun used the approximate
`b2InvSqrt` (one Newton step, ~0.2% error). Coincident particles get weight 1 and a zero normal where
LiquidFun produced inf/NaN. Contacts are emitted in strictly increasing (a, b) order.

**Forces.** As §5, forces are applied in every iteration with the sub-step and cleared after the last
iteration. LiquidFun only applied them in the first iteration (with the sub-step dt), so with
`iterationCount > 1` LiquidFun applied a fraction of the force; that is not reproduced.

**Body contacts (§7).** Each strip queries the trees once into a candidate shape list (with the body
kinematics), then loops particles outer and candidates inner, so body contacts come out sorted by
particle index without a sort. The effective mass uses `bodySim->invMass/invInertia` (v3 inertia is
about the center of mass, which is what LiquidFun computed by subtracting `m |localCenter|²`).
`b2ParticleShapeDistance` ports LiquidFun exactly for circles, segments, chain segments (two-sided,
like the LiquidFun chain) and polygons; rounded polygons and capsules subtract their radius. Touched
dynamic bodies are woken in the serial merge stage. Deferred impulses are applied with the maths of
`b2Body_ApplyLinearImpulse`, including the max linear speed clamp.

**Collision (§7).** The query box is the swept strip AABB grown by the linear slop, and each relative
ray is rejected against the shape AABB before `b2RayCastShape`. v3 reports a ray that starts inside a
shape as a hit with a zero normal; those are ignored, matching LiquidFun whose ray casts report no hit
from inside. LiquidFun added `m (v_old - v_new) / dt` to the particle's own force buffer instead of the
body (momentum was not transferred); per §7 the impulse goes to the body instead. Wall particles do
not push bodies. Bodies hit by collisions are woken in the serial apply stage, which then refreshes the
cached body references. Chain segments are one-sided for this ray cast (v3 semantics).

**dt = 0 and paused.** Zombies are removed (and, since the M2/M3 merge, lifetimes advance) even when
paused (as LiquidFun) or when dt = 0, but the
iterations are skipped when dt = 0 (LiquidFun would divide by zero in its critical velocity and zero
all velocities in `LimitVelocity`).

**Groups.** `groupId` in `b2ParticleGroupDef` (and `b2ParticleDef`) adds the particles to the existing
group; with index set groups this is equivalent to LiquidFun's create and `JoinParticleGroups`
(pairs and triads aside, M2). `b2DestroyParticleGroup` flags the particles as zombies, detaches them and
frees the group id immediately. Group aggregates are computed lazily for all groups of a system by one
ordered pass and cached with a system stamp. Polygon fill uses LiquidFun's half-space `TestPoint`; the
fill AABB has no polygon skin radius, so the lattice is the same but float accumulation of the grid
coordinates can include or exclude a boundary row differently from LiquidFun.

**Task budget.** (Superseded by the one batch driver of M3.) `B2_MAX_TASKS` (256 enqueues per step) is shared with the rigid body step. With 8
workers one particle iteration enqueues about 110 tasks (particle_dam: 120 in total per step). With
more iterations or 32 workers the budget runs out and the driver runs the remaining tasks inline,
which stays correct and deterministic but serial. M3 should fuse adjacent per-strip stages (force,
gravity, pressure accumulate, body pressure; limit velocity and collision; wall and integrate) or
adopt a persistent worker loop.

**Not in M1.** Lifetimes and `destroyByAge` (the system is full when `maxCount` is reached),
`strictContactCheck`, static pressure, extra damping and all other M2 passes; the def fields are
stored. The gather is serial (M3).

**Fidelity check.** The same scenes run against the LiquidFun reference (`liquidfun-rebase`, 1
particle iteration unless noted) agree closely: a pool settles at mean particle height 0.2457 (LF
0.2461); a density 0.4 box floats at 0.678 (LF 0.679), and at 1.037 with 3 iterations (LF 1.036);
the box lowers the particles under it from 0.248 to 0.227 (LF 0.246 to 0.223).

### M2 notes

Notes from implementing M2 (the remaining LiquidFun features), recording where the code deviates from
or refines the sections above. Comparison numbers against the LiquidFun reference are at the end.

**Files.** `src/particle_pairs.c` (pairs, triads, Voronoi diagram port, connection filters, reactive,
elastic, spring, barrier and pending-force stages, index remapping), `src/particle_query.c` (query
index, `OverlapAABB`, `OverlapShape`, `CastRay`, `DestroyParticlesInShape`, `ComputeCollisionEnergy`,
the in-step cell enumeration). The other stages are appended to `particle_solve.c`; join, split and the
group functions to `particle_group.c`; lifetimes, handles and getters/setters to `particle_system.c`.
`particle_step.c` only gained table rows, the static pressure stage wrappers and two condition kinds
(`b2_particleStageNeedsStrictContactCheck` and the per-row static pressure iteration bits).
`particle_sort.c` only gained the lazy buffer gathers and a call to `b2RemapParticlesAfterSort` at the
marked place. Scenes shared by samples and tests are in `shared/particle_scenes.c`; the samples app
registers them in `samples/sample_particles.cpp` and draws particles with an instanced disc shader
(`samples/data/particle.vs/.fs`) through `DrawParticlesFcn`.

**Lazy persistent buffers.** `staticPressures`, `depths`, `expirationTimes` and `handles` live in
`b2ParticleBuffers` (front and back), so the sort gathers them and zombie compaction compacts them.
`accumulations2` (tensile) and `staticPressureScratch` are transient. Buffers are requested when a flag
is first added (`SetParticleFlags` / `SetGroupFlags` side effects as LF; the static pressure buffer is
requested with the flag instead of inside the solve so stages never allocate) and again when the first
capacity is reserved.

**Pairs and triads.** Pairs keep `indexA < indexB` and triads `indexA < indexB < indexC` (the triad
vertex data is permuted with the indices). LiquidFun keeps the creation order, which only matters for
duplicate detection: with normalized indices `Unique` after the stable sort also removes duplicates that
LiquidFun keeps when the same pair or triad is created in a different order (reactive particles). They
are remapped through the inverse permutation after every sort and through the compaction map (dropping
connections to removed particles, preserving order). The serial elastic and spring stages iterate them
in array order. The Voronoi diagram is a direct port, with a FIFO growing like `b2StackQueue`; it
returns no triads when no generator is necessary, where LiquidFun has undefined behavior. Elastic uses
the exact `1 / sqrtf` where LiquidFun uses `b2InvSqrt`; spring skips coincident particles where
LiquidFun divides by zero.

**Group creation, join and split.** LiquidFun calls `UpdateContacts( true )` before connecting new
particles. Outside the step the sorted contacts are stale, so `b2FindParticleContactsInSet` finds the
contacts among the particles of the groups involved (a local 64-bit grid sort, same weight arithmetic as
the contact kernel, zombies skipped). Contacts are only computed when pair flags are present (triads
use the Voronoi diagram). The connection set is "particles of the new group", "particles of groups A and
B" (join filter: one particle in A, one not) or "all particles" (reactive filter). Creating a group into
an existing group (`groupId`) creates a temporary group and joins it, as LiquidFun. The group being
created has an internal `b2_particleGroupBeingCreated` flag (bit 5) so that destruction by age at the
maximum count cannot destroy it while it has no particles yet. Split runs LiquidFun's list merging over
the group's contacts; instead of cloning particles into new groups (new indices, zombies), the particles
of each non-surviving component are moved to a new group, so indices, pairs, triads and handles are
unchanged. New groups get the group flags and user data, strength 1 and an identity transform as
LiquidFun. A split solid group is marked for a depth update (LiquidFun does this through the zombie
clones). Two point proxies without radius are stroked as LiquidFun edges; LiquidFun's multi-shape
groups (`shapes`, `shapeCount`) are not ported (create several groups into one `groupId` instead).

**Static pressure.** LiquidFun's iteration is a Jacobi iteration (accumulate all contacts with the
previous values, then update all particles). It runs as one per-strip stage per iteration with double
buffered values (even iterations read `staticPressures` and write the scratch buffer, odd iterations the
reverse); each strip gathers the contacts of strips s - 1 and s in contact order and writes only its own
particles, so the sums are the same as LiquidFun's scatter. The table has 8 such rows (the LiquidFun
default iteration count), each gated on `iteration < staticPressureIterations`; a serial stage runs the
remaining iterations and swaps the buffers when the count is odd.

**Rigid groups.** LiquidFun computes group statistics lazily on first use in an iteration, which for a
rigid group touching anything is `SolveRigidDamping`, and otherwise `SolveRigid` (after collision). A
serial "rigid statistics" stage computes all group aggregates in one ordered pass just before rigid
damping, so a free-flying rigid group uses its statistics from before collision (collision cannot touch
it anyway). Rigid damping and barrier are serial and apply body impulses immediately (Gauss-Seidel as
LiquidFun) since no task runs concurrently. `b2Rot( angle )` uses `cosf/sinf` as LiquidFun. Rigid
damping is a single sequential-impulse sweep, so the rotation a rigid group picks up on impact depends on
the contact order. In M2 the body contacts were swept in particle index order, i.e. grid order with the
longer axis of the particle bounds as major axis, which differed from LiquidFun's (fixture, then y-major
tag order) and, worse, changed when the fluid's bounding box changed aspect. Since the M2/M3 merge the
rigid group body contacts are visited by shape index, then row of one diameter in y, then x (LiquidFun's
tag has x at 1/256 of a cell), then y and contact index (a total order, sorted with `qsort` from the
arena in the serial stage). See the M2/M3 merge notes for numbers.

**Barrier.** The candidates of a barrier pair are the particles in the cells of the two pair particles
plus one cell around, as LiquidFun's `GetInsideBoundsEnumerator`, found by binary search in the sorted
keys of the current iteration (positions are only integrated at the end of the iteration, so the keys
are current). LiquidFun applies the reaction `-f / dt` with `ParticleApplyForce`, which it integrates in
the next `SolveForce`. Since user forces here apply in every iteration and are cleared after the step,
the barrier reactions are kept in a separate pending-force list (remapped on sort and compaction) that
is applied once at the force position of the next iteration, possibly in the next step.

**Lifetimes.** Expiration times follow LiquidFun exactly (32.32 fixed point time, quantized lifetimes,
negative creation times for infinite lifetimes). `indexByExpirationTime` holds particle indices, so it
is remapped through the inverse permutation after each sort and filtered on compaction like
LiquidFun's `SolveZombie`. Tracking is lazy: it starts with the first finite lifetime, with
`destroyByAge` and `maxCount > 0` at particle creation, or when `SetMaxParticleCount` /
`SetDestructionByAge` enable that combination (LiquidFun tracks every particle as soon as `destroyByAge`
is set, the default). Particles that existed before tracking started get expiration time 0, i.e. they
count as older than all later particles. The lifetimes stage runs in the first iteration of a step;
paused systems (and steps with dt = 0) advance lifetimes and destroy expired particles in
`b2BeginParticleSystem`, as LiquidFun, whose `SolveLifetimes` runs before the paused check (fixed after
the M2/M3 merge; M2 left paused systems frozen). `DestroyOldestParticle` sorts the order
first when it is stale; LiquidFun uses the stale order, which makes a full system destroy the particle
created just before instead of the oldest when several particles are created in one step. The sort
breaks ties by particle index (LiquidFun's `std::sort` is unspecified), so among particles created in
the same granularity tick the choice is spatial. When the system is full, creation destroys the oldest
particle and compacts immediately as LiquidFun.

**Handles.** A per-particle handle buffer (gathered by the sort, compacted on removal) and a handle
table (handle -> index). The table is updated after every sort and compaction. When a particle is
destroyed its handle maps to `B2_NULL_INDEX`; handles are only reused after
`b2ParticleSystem_ReleaseParticleHandle`, so a stale handle never refers to another particle (LiquidFun
frees the handle object with the particle).

**Queries.** Outside the step the particles have moved since the last sort, so the first query builds
a query index (keys of the current positions with the same grid as the sort, sorted index order; the
sort is skipped when the keys are already in order, which is the common case) and reuses it until the
particle state changes (`system->stamp`). Queries iterate the rows of the query box with a binary
search per row. Queries are not thread safe with each other (the index is a cache). `OverlapAABB` uses
LiquidFun's strict inequalities. `OverlapShape` and `DestroyParticlesInShape` test particle centers with
LiquidFun's `TestPoint` semantics (circle, capsule, polygon half spaces, rounded polygons with
`b2PointInPolygon`). `CastRay` copies LiquidFun's maths, including hitting discs of one diameter; the
callback returns -1 to ignore a particle as `b2World_CastRay` (LiquidFun would terminate).
`ComputeAABB` keeps the M1 radius margin (LiquidFun adds the diameter).

**Strict contact check.** Runs per strip on the strip output before the merge: stable sort of each
particle's body contacts by decreasing weight, then LiquidFun's predicate (at most 4 contacts per
particle because of LiquidFun's post-increment, projection test with `TestPoint` then `ComputeDistance <
linear slop`). Segments and chain segments have no area for `TestPoint`, as LiquidFun edges.

**Body coupled passes.** Viscous and extra damping have per-strip body stages with the deferred
impulses of M1; rigid damping writes bodies directly from its serial stage.

**Buffer access (M1 nit).** `GetPositions` / `GetVelocities` now return const pointers and no longer
invalidate the group aggregate cache. `GetMutablePositions` / `GetMutableVelocities` (and the single
particle setters) bump the system stamp, which invalidates group aggregates and the query index.

**Group fill.** Polygon fills now extend the fill AABB by LiquidFun's polygon skin (`2 * linear slop`), so
lattice points on the upper boundary are included as in LiquidFun (the M1 note on boundary rows). The
color mixing scene now has exactly LiquidFun's particle count (468).

**Not ported.** Stuck particle detection, user supplied buffers, contact/destruction listeners and filters
(§8), multi-shape group definitions, LiquidFun's `b2ParticleGroupDef::shapes`. Recording and snapshots
still do not cover particles.

**Fidelity check (M2).** Same scenes against the LiquidFun reference (`liquidfun-rebase`, 1 particle
iteration, radius 0.05; programs in the session scratchpad). LiquidFun first, then this port:
elastic block on the floor after 3 s keeps a height of 0.587 / 0.569 (water 0.120 / 0.124), 200 / 200
triads; spring block 94 / 94 pairs, max stretch 0.212 / 0.211, height 0.191 / 0.190; viscous shear mean
speed after 20 steps 0.876 / 0.879 (water 0.9795 / 0.9798); two overlapping particles after 10 steps:
powder 0.481 / 0.480, repulsive in different groups 1.429 / 1.430, same group and water stay at 0.030;
tensile blob max radius 0.5303 -> 0.4508 / 0.4500 (water unchanged); static pressure column max weight
2.81 / 2.93 and mean height 1.127 / 1.065 (water 4.73 / 4.62 and 0.553 / 0.578); color mixing 312 of
468 / 312 of 468 mixed particles; barrier: 0 / 0 crossings, 113 / 113 without the barrier flag; solid
group depth max 0.4495 / 0.4500, intruder ejection speed after one step 2.63 / 2.64 (the following
cavity motion is chaotic); rigid circle rolling on the floor: angle after 2 s -1.1019 / -1.1022; rigid
box floating in water: center (0.121, 0.481) / (0.113, 0.494), angle -0.007 / -0.062. A rigid circle
falling on a ramp reaches the same place but its rotation after the impacts differs (contact order,
see Rigid groups; improved after the M2/M3 merge).

### M3 (performance)

Notes from implementing M3 on branch `liquidfun-perf`. Kept as a separate subsection so the M2 notes
merge cleanly.

**One task batch per system and step.** The coroutine of §5 staged one batch per parallel stage (two
per colored stage), about 110 tasks per iteration with 8 workers, which ran into the per step task
budget of hosts (`B2_MAX_TASKS` = 256 in the built-in scheduler, 128 in the enkiTS glue of the WASM
bindings). `b2AdvanceParticles` now stages one batch per particle system and step: `min(
workerCount, count / B2_PARTICLE_PARTICLES_PER_TASK )` tasks, at least one, of `b2_taskParticles`.
`b2EndParticleSystem` runs on the main thread in the next `b2AdvanceParticles` call.
`b2ParticleStepContext::stepTaskCount` counts the tasks of the step (tested: 8 workers, 8
iterations, two systems: 9 tasks, 15 enqueues for the whole step).

The batch uses the persistent worker idiom of `solver.c`:

- The first task to arrive wins a CAS on `orchestratorClaimed` and becomes the orchestrator. It
  walks the stage table for every iteration. Serial stages run inline on it, with its own
  `workerIndex`.
- A per strip stage, each colour of a colored stage, and each parallel loop of a serial stage
  (`b2ParticleParallelFor`) becomes a *slot*: function, kind, colour, item count, block size. The
  orchestrator writes the slot into a fresh element of `slots` and publishes it by storing the
  slot's sequence number (index + 1) to the atomic `stageSequence` (sequentially consistent). It
  then claims blocks like a worker and spins (`b2Pause`) until the slot's `completionCount` equals
  its block count.
- Other tasks spin on `stageSequence` with the solver's back-off (two `b2Pause` per spin, `b2Yield`
  after five spins), run the latest slot and exit when `stageSequence` is
  `B2_PARTICLE_DONE_SEQUENCE` (`INT_MAX`).
- A block is claimed with a CAS on its stamp in `blockStamps` from any value below the slot's
  sequence to the sequence. Each task starts at a staggered block (`GetWorkerStartIndex` of the
  solver) and sweeps the ring, so a task tends to get the same strips in every stage. A task adds
  the number of blocks it ran to `completionCount` once per slot.
- Why this is safe: a slot is written once before it is published and never reused within the batch
  (the slot array is sized at staging to `iterationCount * ( 2 * stageCount +
  B2_PARTICLE_RANGE_SLOTS_PER_ITERATION )`; if it runs out the orchestrator runs the remaining slots
  inline). Stamps only grow, and the orchestrator publishes a new slot only after every block of the
  previous one completed, so all blocks of an older slot carry stamps at least as large as that
  slot's sequence: a task that wakes up late with an old sequence can never claim anything, and it
  never reads a descriptor that changed. A task that starts after the done sentinel exits at once.
  The orchestrator alone completes every slot, so a host that runs the tasks of a batch one after
  another, in any order, works (tests: reverse order with 4 workers, forward order with 8 workers,
  both on one thread).
- `workerIndex` passed to stage functions is the task index, unique among the tasks of the batch and
  `< workerCount`.
- Strip counts may change between iterations: every slot carries its own item count. `blockStamps`
  holds `max( count / B2_PARTICLE_STRIP_TARGET + 1, B2_PARTICLE_MAX_RANGE_BLOCKS )` entries
  (particles are not created during the step, zombie removal only lowers the count); a slot with
  more blocks gets larger blocks.
- Results do not depend on which task runs which block: per strip stages write only to their strips,
  colored slots are separated by the completion wait, and the merged arrays are concatenated in
  strip order. Hashes are unchanged from M1.

**World structures in serial stages.** Serial stages (zombies, sort, merge with `b2WakeBody`,
impulse application) now run on whichever thread got the orchestrator role, while the other particle
tasks only spin on `stageSequence`. Nothing else in the world runs concurrently: `b2_stepParticles`
is the first phase after `b2_stepBegin`; the deferred tree rebuild task is staged later, in
`b2_stepSelfPairs` / `b2_stepCollide`, and the previous step joined its tree task before `b2EndStep`
(`b2EndStep` asserts `treeStaged == false`). The world arena (`world->stack`) is only used by the
orchestrator. Synchronisation between the main thread, the orchestrator and the workers goes through
the task system and the sequentially consistent atomics above.

**`b2ParticleParallelFor( world, fcn, context, itemCount, blockSize )`** runs a loop over the tasks
of the batch when called from a serial stage on the orchestrator, and serially otherwise (for
example when tests call stage functions directly). The sort and the merge use it. The pair, triad
and handle remap hook at the end of `b2GatherParticles` stays serial and sees the full permutation;
the `B2_GATHER` lines are unchanged, the macro now gathers each buffer with a parallel loop.

**Sort (§4).** Fixed blocks of `B2_PARTICLE_SORT_BLOCK_SIZE` (2048) particles, independent of the
worker count: parallel bounds (four accumulators, min/max are exact so any order gives the same
bounds), parallel keys with the same double arithmetic (the compiler vectorises it two wide on
NEON), per block sortedness, AND/OR of the keys and the histogram of the first digit. The LSD radix
sort is a parallel stable counting sort per digit with per block histograms; offsets are bucket
major, block minor, which reproduces the serial stable sort exactly. Digits are chosen from the key
bits in use (from the grid: minor bits plus the bits of the largest major cell): the fewest passes
of at most 10 bits (the dam: 17 bits, two passes of 9 bits instead of three of 8). Large systems use
larger blocks (at most `B2_PARTICLE_SORT_MAX_BLOCKS` = 64) so the serial offset pass stays small;
the sort result does not depend on the blocks. Digits that are constant over all keys are skipped.
Higher digits of the nearly sorted keys come in long runs, so histogram and scatter keep the run's
counter in a register (the chain of increments of one counter through memory was the bottleneck).

**Contacts (§6).** `particle_simd.h` gives four wide operations for SSE2 (also WASM via Emscripten
`-msse2 -msimd128`), NEON and a scalar emulation (`BOX2D_DISABLE_SIMD`), selected by the `B2_SIMD_*`
macros. The wide kernel loads four consecutive positions, de-interleaves them (`vld2q_f32` /
shuffles), computes `d² = dx·dx + dy·dy`, `invD = 1 / sqrt( d² )`, `weight = 1 − ( d²·invD
)·invDiameter` and `normal = invD·d` with the operations and order of the scalar kernel. Add, sub,
mul, div and sqrt are correctly rounded on all three paths and the build disables contraction
(`-ffp-contract=off`), so the contacts are bit identical (the brute force test compares bit for bit,
and the determinism hashes are the same with SIMD on and off). Coincident lanes are selected to
weight 1 and a zero normal. Contacts are written branch free: all four lanes are stored (transposed
into the 24 byte contact layout) and the output count advances over the hit lanes only. Loads stay
inside `[0, runEnd)`: the last chunk of a run is shifted down to end at the run end and the lanes
before the run are masked. Particles of one cell share the end of run 1 and all of run 2, so the
cursors advance once per cell. AVX2 was not added: runs are short (a few cells), eight lanes would
mostly be masked.

**Merge.** Prefix sums are serial, the copies run in parallel over strips. The merged arrays now
grow geometrically: `b2Array_Resize` reserves the exact count, and while a fluid compresses the
contact count grows nearly every iteration, so M1 reallocated and copied the 11 MB contact array of
the dam almost every iteration (most of M1's 0.5 ms merge).

**Body contacts (§7).** Candidates are culled per grid row: the grown box of a candidate maps to a
cell range (same double arithmetic and clamping as the keys, which is monotone) and so to one key
range per row, found by binary search. Only the union of the ranges is visited and a particle is
tested only against candidates whose range contains it. Contacts and their order are unchanged (a
test compares every strip with the unculled loop). Candidates beyond 32 per strip, and candidates
with a non-finite box, are not culled.

**Profiling.** Defining `B2_PARTICLE_PROFILE` accumulates the wall time of every stage and of the
sort sub-steps in the global `b2_particleProfile` (orchestrator only, not thread safe across
worlds).

**Tuning.** `B2_PARTICLE_STRIP_TARGET` and `B2_PARTICLE_STRIPS_PER_BLOCK` can be overridden with
`-D`. Claiming one strip per block is best (2 and 4 strips per claim are 5 to 25% slower at 8
workers). A strip target of 256 is about 5% faster at 4 and 8 workers than 1024, but the strip
partition sets the processing order of the colored stages, so changing it changes results; the
default stayed 1024 in M3 so the M1 determinism hashes held. It is 256 since the M2/M3 merge (see
below). `B2_PARTICLE_PARTICLES_PER_TASK` (1024) no longer follows the strip target.

**Stage fusion** was not done. Small per strip stages (gravity, pressure accumulate, body pressure,
limit velocity, integrate) cost 4 to 10 µs each at 8 workers on the dam, mostly the
publish/claim/wait round trip, about 50 µs per iteration in total (3%). Fusing them needs no stage
function changes: a table level "fuse with next" flag (or a run of consecutive `PerStrip` rows with
no serial row between them) could publish one slot whose block runs the stage functions of the run
in order on the same strips. That is valid because per strip stages only touch their own strips.

**Determinism.** Unchanged hashes (strip target 1024) for the determinism test: `0x962C23F2` / `0xD3F44FC5` (single
precision) and `0x3E6D09D0` / `0x682013E2` (double precision), for 1, 2, 4 and 8 workers, both pull
orders, SIMD on and off, and the WASM build (SSE2 path through WASM SIMD, run in node).

### Merging M2 and M3

M2 (features) and M3 (driver, SIMD, parallel sort) were developed in parallel and merged on
`liquidfun`. The merge changed no results: the all features hashes (`0x4ACA9F51` / `0x9948E0E5`
single, `0x1258E2E2` / `0x43C144B9` double) and the dam hashes above were reproduced for 1, 2, 4 and 8
workers, both pull orders and SIMD on and off, before any tuning.

- **Slot budget.** With M2's table (54 rows, of which 25 are per strip and 10 colored) an iteration
  publishes at most 45 stage slots plus at most 21 parallel loops (bounds, keys, up to 7 radix
  passes, 11 buffer gathers, the merge), within `2 * stageCount + B2_PARTICLE_RANGE_SLOTS_PER_ITERATION`
  = 140. The 8 static pressure rows are ordinary per strip rows; iterations beyond 8 run inside the
  serial "static pressure end" stage and publish nothing. The all features scene publishes 58 slots per
  iteration. `b2ParticleStepContext::stepInlineSlotCount` counts slots that fell back to inline
  execution because the slot array was exhausted; the task budget and all features tests require 0.
- **Serial M2 stages on the orchestrator.** No M2 stage uses `workerIndex` or per worker scratch.
  Depth, rigid statistics (group aggregates) and the sort use the world arena from serial stages, which
  run only on the orchestrator while the other tasks wait, so the arena is never used concurrently.
- **Gathers.** M2's lazy buffers (`staticPressures`, `depths`, `expirationTimes`, `handles`) are gathered
  with M3's parallel `B2_GATHER`; `b2RemapParticlesAfterSort` (pairs, triads, handles, pending forces,
  expiration order) stays serial, after all gathers.
- **Strict contact check** still runs per strip on the strip outputs (contacts, body ids, candidates)
  before the merge; M3's culled body contact stage produces the same per strip layout and order.
- **Particle count.** Particles are only created through the API, outside the step. Lifetimes (first
  iteration) only set zombie flags and the zombie stage only lowers `count`, so block stamps sized from
  `count` at staging stay sufficient.

**Strip target 256 and expected hashes.** After the merge the default strip target became 256, which
changes results. The tests now check fixed expected hashes for the default target (like
`shared/determinism.h` for rigid bodies), in addition to comparing 1, 2, 4 and 8 workers, the reverse
pull order with 4 workers and the single threaded forward pull order with 8 workers:

| scene, iterations | single precision | double precision |
|---|---|---|
| dam (`ParticleDeterminismTest`), 1 | `0x765A9E97` | `0x5576A5C0` |
| dam, 2 | `0xCCFDF3BD` | `0xD6070A32` |
| all features (`ParticleAllFeaturesDeterminismTest`), 1 | `0xE1A1AA16` | `0xEE616BB5` |
| all features, 2 | `0x1E88F7C2` | `0x3736C10E` |

(Values after the collision prediction fix of §7; before it the dam hashes were `0x3A9F871F` /
`0x3850B0E3` and `0x39C2DDE9` / `0xAB500A56`, the all features hashes `0x0B71C46E` / `0x2890DC8E` and
`0xC11E49BF` / `0x503173A0`.)

They are the same in Debug, RelWithDebInfo and Release, with SIMD on and off. Re-baselining found
that rigid groups rotated with `cosf` / `sinf`: optimized builds on macOS merge the two into
`__sincosf_stret`, which rounds differently, so Debug and Release disagreed on the all features hash.
`b2MakeParticleRot` now computes the rotation with double precision range reduction and Taylor
polynomials (correctly rounded operations only), which is also independent of the C library.

**Rigid damping order.** M2 found that the rotation of a rigid group after impacts depended strongly
on the body contact order of `SolveRigidDamping`, and that ours changed with the major axis of the grid.
The rigid group body contacts are now swept in LiquidFun's order (shape, y row, x; see Rigid groups),
independent of the grid. A rigid circle (radius 0.3, particle radius 0.05) falling on a ramp, final
angle after 2 s, LiquidFun / before / after:

| scene | LiquidFun | grid order, x major / y major | sorted, x major / y major |
|---|---|---|---|
| ramp | 0.333 | -0.629 / 0.330 | 0.328 / 0.328 |
| ramp, then water poured on it | 0.251 | -1.404 / 0.010 | -0.099 / 0.162 |
| ramp in a container with water (M2 test) | -0.213 | -1.050 / -0.339 | -0.159 / -0.220 |
| circle rolling on the floor | -1.102 | -1.102 / -1.102 | -1.102 / -1.102 |
| rigid box floating in water (no body contact) | -0.007 | -0.018 / -0.036 | unchanged |

Without fluid the result no longer depends on the major axis (`ParticleRigidOrderTest` flips it with
a far away wall particle; the angles agree to 1e-6 and match LiquidFun within 0.005). With fluid the
remaining spread comes from the fluid itself: every colored stage is Gauss-Seidel in strip order, so the
fluid, and through it the rigid group, still depends on the grid order. Sorting the particle-particle
contacts of the rigid damping stage in the same way as well (tried) did not bring the water scenes
closer to LiquidFun (-0.089 / -0.098 in the container scene, the floating box got worse) and was not
kept. The positions after 2 s agree with LiquidFun within about 0.1 in all scenes.

**Strip target benchmark (merged branch).** `benchmark -b=<name> -t=8 -r=3`, Release, Apple Silicon,
best of 3 ms for the whole run, the two targets built from the same sources and run interleaved twice
(the machine was shared with other jobs, load average 5 to 8, so single runs are noisy; second round):

| benchmark | target | 1 worker | 2 | 4 | 8 |
|---|---|---|---|---|---|
| particle_dam | 1024 | 2862 | 1499 | 831 | 568 |
| particle_dam | 256 | 2842 | 1479 | 801 | 535 |
| particle_dam_large | 1024 | 5201 | 2704 | 1477 | 988 |
| particle_dam_large | 256 | 5068 | 2640 | 1433 | 943 |

**Final benchmark (tip, strip target 256, after the collision prediction fix).** Same method, best of
3, two rounds, the better per cell (machine shared, load average 6 to 8): particle_dam 2843 / 1486 /
793 / 526 ms and particle_dam_large 5079 / 2634 / 1438 / 972 ms for 1 / 2 / 4 / 8 workers.

## Gum and adhesion (not LiquidFun)

Two particle flags that LiquidFun does not have, for chewing gum, toffee and mud. Both are gated like the
other features: the stages only run when a particle has the flag (or, for the bond solve, when bonds
exist), so systems without them run the same stages as before and the determinism hashes above are
unchanged. Code in `src/particle_gum.c`, tests in `test/test_particle_gum.c`, scene "Gum" in
`shared/particle_scenes.c`, benchmark `particle_gum`.

**API.** `b2_gumParticle = 1 << 18` and `b2_adhesiveParticle = 1 << 19` (bits 9 and 14 to 17 stay reserved
for LiquidFun's listener and filter flags). New `b2ParticleSystemDef` fields with `_Set/Get` functions:
`gumStrength` (0.25), `gumBreakStretch` (2.5), `gumPlasticity` (2 per second), `gumMaxBonds` (8, clamped to
1..16), `gumBondDistance` (1.1 diameters, clamped to 0..1.5), `adhesionStrength` (200 m/s²).
`b2ParticleSystem_GetGumBonds` / `_GetGumBondCount` return the bonds as `b2ParticlePair`s whose `distance` is
the current rest length (for drawing strings).

**Bonds.** Gum bonds are pairs in their own array, `system->gumBonds`, rather than in `system->pairs`. They use
the pair machinery (`b2ParticlePair`, normalized `indexA < indexB`, remapped through the inverse permutation
after every sort and through the compaction map after zombie removal, order preserving) but a separate array
keeps spring and barrier pairs exactly LiquidFun (a spring + gum group has the same spring pairs as a spring
group, tested), lets the gum stages skip non-gum pairs without a flag test, and gives the bindings a buffer
of bonds only.

- *Group creation and join* bond the gum particles of the group (or across the two joined groups, with the
  LiquidFun connection filters) closer than `gumBondDistance`. The default 1.1 diameters includes the
  diagonals of the fill lattice (stride 0.75 diameters, diagonal 1.06): with axis neighbours only, a square
  lattice is a mechanism with no Poisson effect and a pulled strand stretched without thinning. The set
  contact search got a range parameter for this (`b2FindParticleContactsInSetRange`; the diameter for
  contacts, unchanged results). With 8 neighbours the default `gumMaxBonds` is 8.
- *In the step* a serial stage after the contact merge ("gum bonds") bonds touching gum particles. Contacts
  are in strip order, which is deterministic, and are visited in order. A contact bonds if both particles
  are gum, closer than `gumBondDistance` (in the step contacts are closer than one diameter anyway), not
  bonded yet, and both have fewer than `gumMaxBonds` bonds. The bond lists are rebuilt per call from the
  bond array with a counting pass into an arena table of `count * stride` (`stride = max( gumMaxBonds,
  largest existing count )`), O(particles + bonds + contacts); the existence test scans the at most 16
  partners of one particle. The rest length is the current distance clamped to [0.5, 1.5] diameters.
- *Solve* ("gum", serial, after "spring"): each bond as LiquidFun `SolveSpring` with the rest length as
  the spring length and `gumStrength * pair strength` as stiffness (velocity level, predicted positions).
  Then plasticity: the strain beyond a 10% yield strain (`B2_PARTICLE_GUM_YIELD`) creeps toward the current
  length at `gumPlasticity` per second (`r0 += min( 1, plasticity dt ) * excess`), within [0.5, 1.5]
  diameters. Without the yield every resting blob slowly flowed flat like honey; with it a blob keeps its
  shape under its own weight and only large deformations (pulling, impacts) are permanent. A bond breaks
  (is dropped) when its predicted length exceeds `gumBreakStretch` times its rest length, or when one of its
  particles lost the gum flag (so clearing the flag releases a particle). Removal is an order preserving
  in-place compaction of the same serial loop.
- Bonds stretch over several grid rows, so unlike contacts they have no strip locality and the stages are
  serial, as spring and elastic. Arena memory is only used by the orchestrator.

Gum particles are otherwise ordinary (pressure, damping, collision); add `b2_viscousParticle` for a slower,
syrupy look.

**Behaviour** (radius 0.05, 60 Hz, 1 iteration; `ParticleGumStrandTest` and friends). A gum bar between two
blocks pulled apart at 1 m/s: the mean rest length grows from 0.089 to 0.123 (plastic), the middle of the
bar thins from 0.150 to 0.072 wide, and the strand breaks after 3.1 s into two pieces that stay partly
stretched. Two gum discs thrown at each other fuse: 8 bonds form between them, they bounce once and move
as one. A gum ball dropped on the floor splats and settles (max speed 0.02 m/s after 6 s). In the Gum scene
a kinematic foot stamping into a gum puddle pulls a tent of gum up that strings out and snaps.

Things that did not work: rest lengths capped at one diameter with a high break stretch made the strand
behave like a stiff net that snapped at the handles; a 0.7 diameter minimum rest stopped the lateral
contraction (no thinning); creep without a yield strain made all gum flow flat.

**Adhesion** ("body adhesion", per strip, after "gum", then "body adhesion apply", serial). For each body
contact of an adhesive, non-wall particle, the relative velocity to the body at the particle is split into
normal (toward the shape) and tangential parts. Within a velocity budget per iteration the contact
- removes separating normal velocity, and pulls a particle that is farther than one radius from the surface
  toward it (approach speed half the gap per sub-step); it never pushes the particle away,
- removes the sliding velocity, within the same budget (friction like).

The budget is `adhesionStrength * dt`, full while the particle touches (weight >= 0.5) and fading to zero at
one diameter, *plus the push the contact got in the body pressure stage of the same iteration* (LiquidFun's
`velocityPerPressure * w * ( accumulation + pressurePerWeight * w )`, recomputed; the accumulations are
unchanged since). That push grows as 1 / dt (LiquidFun's pressure stiffness scales with the critical
velocity), so without the second term a blob that hung from a ceiling with 1 and 2 iterations fell with 3
and more. With it, the pull that peels a blob off is the same for 1, 3 and 8 iterations
(`ParticleAdhesionCeilingTest`: 35 particles, 7 touching, hold at 3 g extra pull, peel at 7 g). The impulse
uses the effective mass of the contact and its reaction goes to the body through the deferred body impulse
array (`ParticleAdhesionReactionTest`: an adhesive slab moving away from a free box drags it along,
momentum conserved to 1e-4). Static bodies only hold. Mud is `b2_adhesiveParticle` (+ viscous) without gum:
each touching particle sticks, the rest drips off.

Adhesion runs after the gum solve on purpose: run before it, the bonds of a hanging blob pulled the top row
off the ceiling every iteration (Gauss-Seidel order, the last stage wins).

**Determinism.** All gum stages are serial or per strip with deferred body impulses, so worker count and
task order do not matter. `ParticleGumDeterminismTest` (about 7000 particles: gum, gum + spring, viscous gum,
mud, water, a kinematic foot, a ceiling blob, dynamic boxes; 150 steps) expects `0x0272E47E` / `0xF0C6416A`
(single, 1 / 2 iterations) and `0x5D1DFB37` / `0x9007969A` (double) for 1, 2, 4, 8 workers, reverse and
forward pull orders, Debug, RelWithDebInfo and Release, SIMD on and off. The dam (`0x765A9E97` /
`0xCCFDF3BD`, double `0x5576A5C0` / `0xD6070A32`) and all features (`0xE1A1AA16` / `0x1E88F7C2`, double
`0xEE616BB5` / `0x3736C10E`) hashes are unchanged.

**Cost.** `benchmark -b=<name> -t=8 -r=3`, Release, Apple Silicon, best of 3 interleaved rounds, ms for
the whole run (300 steps; the machine was shared, load average 7 to 12, so single numbers are noisy):

| benchmark | 1 worker | 4 | 8 |
|---|---|---|---|
| particle_dam before gum (447917d) | 2928 | 922 | 631 |
| particle_dam with gum (unused) | 2914 | 866 | 641 |
| particle_gum (the same 53k particle dam, all gum + adhesive) | 4584 | 2477 | 2327 |

Unused, gum and adhesion cost nothing measurable (the stages are skipped, the remaps test one more
count). The all gum dam costs 1.6 times the water dam on one worker, but the bond stages are serial, so it
hardly scales: with `B2_PARTICLE_PROFILE`, 300 steps on 8 workers spend 1412 ms in "gum" (the bond solve,
about 200k bonds, 4.7 ms per step) and 444 ms in "gum bonds" (formation), of 3014 ms of particle stages.
Typical gum (a few blobs of hundreds to thousands of particles) costs well under a millisecond per step.
Ways to make big gum cheaper if needed: keep the bond array sorted by indexA (the bonds keep their
creation order, so the solve gathers randomly; a radix sort per iteration would change results but stay
deterministic), and solve bonds by strip colours spaced by the longest possible bond (3.75 diameters, so
6 colours) instead of serially.
