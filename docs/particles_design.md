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

Functions (non-exhaustive; mirror LF's `b2ParticleSystem` / `b2ParticleGroup` surface):

- `b2DefaultParticleSystemDef`, `b2CreateParticleSystem( worldId, &def )`, `b2DestroyParticleSystem`,
  `b2ParticleSystem_IsValid`, getters/setters for every def tuning field, `Get/SetPaused`.
- `b2ParticleSystem_CreateParticle( systemId, &def ) -> int` (current index),
  `_DestroyParticle( systemId, index )` (sets zombie flag, removed in the next step),
  `_DestroyParticlesInShape( systemId, const b2ShapeProxy*, b2Transform )`,
  `_GetParticleCount`, `_SetParticleFlags/GetParticleFlags`, `_ApplyForce`, `_ApplyLinearImpulse`
  (single particle and index range), lifetime get/set.
- Buffers: `b2Vec2* _GetPositions`, `_GetVelocities`, `b2ParticleColor* _GetColors`,
  `const uint32_t* _GetFlags`, `const float* _GetWeights`, `void** _GetUserData`,
  `const int* _GetGroupIndices`, and `_GetContacts` / `_GetBodyContacts` + counts.
  **Buffer pointers and particle indices are invalidated by `b2World_Step` and by particle
  creation/destruction** (particles are re-sorted). This is the main behavioural difference from LF.
- Stable references (replaces LF `b2ParticleHandle`): `b2ParticleSystem_GetParticleHandle( systemId, index ) -> int`
  (lazily allocates a slot), `_GetParticleIndex( systemId, handle ) -> int` (`B2_NULL_INDEX` once the
  particle is destroyed), `_ReleaseParticleHandle`. Per-particle `userData` is also carried through sorts.
- Queries: `b2ParticleSystem_OverlapAABB( systemId, aabb, fcn, ctx )`,
  `_OverlapShape( proxy, xf, … )`, `_CastRay( origin, translation, fcn, ctx )`, `_ComputeAABB`.
- Groups: `b2CreateParticleGroup( systemId, &def )`, `b2DestroyParticleGroup` (destroys its particles),
  `b2ParticleGroup_IsValid`, `_GetParticleCount`, `_GetMass`, `_GetInertia`, `_GetCenter`,
  `_GetLinearVelocity`, `_GetAngularVelocity`, `_GetTransform`, `_ApplyForce`, `_ApplyLinearImpulse`,
  `_Get/SetFlags`, `_Get/SetUserData`, `b2JoinParticleGroups( a, b )`, `b2SplitParticleGroup( g )`.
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

Step-temporary memory comes from the world arena on the main thread only. Per-strip output arrays
(contacts, body contacts, candidate shapes) are heap `b2Array`s owned by the system and reused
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
   particles (tunable constant, start with 1024). A strip never splits a row.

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

The particle step is a hand-rolled coroutine driven by a **stage table**, because the pull-model
task API returns one batch at a time:

```c
typedef enum { b2_particleStageSerial, b2_particleStagePerStrip, b2_particleStageColored } b2ParticleStageKind;
typedef void b2ParticleStageFcn( b2ParticleSystem* system, b2ParticleStepContext* context,
                                 int stripStart, int stripEnd, int workerIndex );
typedef struct { const char* name; b2ParticleStageKind kind; b2ParticleStageFcn* fcn;
                 uint32_t particleFlags, groupFlags; /* run only if any present; 0 = always */ } b2ParticleStage;
```

`bool b2AdvanceParticles( world, stepContext )` keeps a cursor (system, iteration, stage, colour).
Serial stages run inline. `PerStrip` stages stage one `b2StageParallelFor` over all strips
(`minRange = 1`). `Colored` stages stage one parallel-for over even strips, and on the next call
one over odd strips. It returns true when it staged a batch, false when all systems are done.
Adding a solver pass = writing one function + one table row.

Per-iteration stage order (LF `b2ParticleSystem::Solve` order, `dt = stepDt / iterationCount`):

| stage | kind | notes |
|---|---|---|
| lifetimes, zombie removal + compaction | serial | as LF `SolveLifetimes`, `SolveZombie`; removes empty groups, remaps pairs/triads/handles |
| sort + rows + strips | serial (gather parallel later) | §4 |
| find contacts | per-strip, then serial concat | §6 |
| find body contacts | per-strip, then serial concat + wake bodies | §7 |
| compute weights | colored (+ body contacts per-strip) | |
| depth (`needsUpdateDepth` groups) | serial | as LF `ComputeDepth` |
| reactive pairs/triads | serial | as LF |
| force | per-strip | `v += dt * invMass * f` |
| viscous, repulsive, powder, tensile (2 passes), solid, colour mixing | colored | as LF |
| gravity | per-strip | world gravity × `gravityScale` |
| static pressure | colored × `staticPressureIterations` | as LF |
| pressure | per-strip (accumulate limits) + colored (apply) + body contacts per-strip | as LF |
| damping, extra damping | colored + body contacts per-strip | Gauss-Seidel inside strip order |
| elastic, spring | serial | pairs/triads have no spatial locality |
| limit velocity | per-strip | |
| rigid damping, barrier | serial | |
| collision | per-strip | §7 |
| rigid | serial aggregate + per-strip apply | |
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
If tests show tunnelling with fast kinematic bodies, revisit.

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

**dt = 0 and paused.** Zombies are removed even when paused (as LiquidFun) or when dt = 0, but the
iterations are skipped when dt = 0 (LiquidFun would divide by zero in its critical velocity and zero
all velocities in `LimitVelocity`).

**Groups.** `groupId` in `b2ParticleGroupDef` (and `b2ParticleDef`) adds the particles to the existing
group; with index set groups this is equivalent to LiquidFun's create and `JoinParticleGroups`
(pairs and triads aside, M2). `b2DestroyParticleGroup` flags the particles as zombies, detaches them and
frees the group id immediately. Group aggregates are computed lazily for all groups of a system by one
ordered pass and cached with a system stamp. Polygon fill uses LiquidFun's half-space `TestPoint`; the
fill AABB has no polygon skin radius, so the lattice is the same but float accumulation of the grid
coordinates can include or exclude a boundary row differently from LiquidFun.

**Task budget.** `B2_MAX_TASKS` (256 enqueues per step) is shared with the rigid body step. With 8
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
default stays 1024 so the M1 determinism hashes hold. Revisit together with the M2 hashes.

**Stage fusion** was not done. Small per strip stages (gravity, pressure accumulate, body pressure,
limit velocity, integrate) cost 4 to 10 µs each at 8 workers on the dam, mostly the
publish/claim/wait round trip, about 50 µs per iteration in total (3%). Fusing them needs no stage
function changes: a table level "fuse with next" flag (or a run of consecutive `PerStrip` rows with
no serial row between them) could publish one slot whose block runs the stage functions of the run
in order on the same strips. That is valid because per strip stages only touch their own strips.

**Determinism.** Unchanged hashes for the determinism test: `0x962C23F2` / `0xD3F44FC5` (single
precision) and `0x3E6D09D0` / `0x682013E2` (double precision), for 1, 2, 4 and 8 workers, both pull
orders, SIMD on and off, and the WASM build (SSE2 path through WASM SIMD, run in node).
