# AlexDoor-XAS technical wiki

AlexDoor-XAS studies how the choice of action space affects a humanoid
robot's ability to open unfamiliar doors. Start with [project status](status.md)
for demonstrated capabilities, limitations and open questions. The
[repository guide](../../README.md) gives the first commands to run.

## Review the evidence

| Question | Primary record |
|---|---|
| What did the frozen learned controller achieve? | [Full-cycle ACT on D1 and D2](experiments/a1-full-act.md) |
| Did the earlier controller transfer to unfamiliar doors? | [Staged A1 and the six-door development pilot](experiments/a1-contact-plateau.md) |
| Which demonstrations qualified for learning? | [Whole-cycle teacher collection and contact studies](experiments/observed-cycle-collection.md) |
| What happened in the earlier policy comparisons? | [A1/A2 pilots and training source audit](experiments/policy-pilot-results.md) |
| Where are the recordings, scores and archives? | [Datasets](../../datasets/README.md) and [preserved evidence](../../outputs/evidence/README.md) |
| Which milestones changed the direction of the project? | [Development log](log.md) |

## Run or extend the system

- [Architecture and entry points](topics/system-architecture.md) maps maintained workflows to their consumers.
- [Robot, runtimes and contact](topics/purdue-b1-robot-and-contact.md) covers Alex003, control, assets and simulator setup. See [paired physics benchmarks](topics/paired-physics-benchmarks.md) for backend comparisons.
- [Perception setup](topics/perception-model-setup.md) covers local models and diagnostics. [Door perception](topics/shared-door-perception.md) defines provider behavior and observation limits.
- [Episode and dataset contracts](topics/episode-and-dataset-contracts.md) define storage, masks and normalization.
- [Action representations and adapters](topics/action-representations-and-adapters.md) and [pre-A4 initialization](topics/pre-a4-initialization-and-hinge-budget.md) define commands and the hinge error budget.
- [Policy stack](topics/learned-policy-stack.md) describes the shared ACT and Diffusion interfaces.
- [Pilot workflows](topics/b1-policy-pilot.md) covers teacher intake, temporal policies, diagnostics and prospective selection.
- [Full-task A1](topics/full-task-a1.md) covers the single-policy data and checkpoint lineage. See [cluster training](topics/cluster-training.md) for CUDA jobs.

## Implementation and evaluation requirements

The phase pages distinguish implemented contracts from remaining work.

1. [Phase 4 · Robot and task configuration](implementation_phases/phase-4-robot-and-task-configuration.md)
2. [Phase 5 · Door corpus and qualification](implementation_phases/phase-5-door-corpus-and-qualification.md)
3. [Phase 6 · Perception, actions and demonstrations](implementation_phases/phase-6-perception-actions-and-demonstrations.md), including [operational perception and contact](implementation_phases/phase-6-0-operational-perception-and-contact.md)
4. [Phase 7 · Training and generalization evaluation](implementation_phases/phase-7-training-and-generalization-evaluation.md)

Design decisions cover the [visuoproprioceptive benchmark](decisions/visuoproprioceptive-generalization-benchmark.md),
[matched action representations](decisions/door-relative-task-and-matched-representations.md),
[position-only execution](decisions/calibrated-position-only-alex-v2-execution.md)
and [nested scale views](decisions/one-scale-master-with-nested-views.md).

## Perception studies

- [Earlier estimators and qualification findings](experiments/b1-perception-findings.md)
- [Geometry, hinge estimation and action consumers](experiments/perception-geometry.md)
- [SAM3 and Point2Pose selection](experiments/perception-selection.md)
- [Registration and reference renewal](experiments/perception-registration.md)
- [Runtime costs and optimization decisions](experiments/perception-performance.md)

## Historical B0 benchmark

The [B0 overview](topics/alex-v2-benchmark.md) covers the retired runtime
and earlier phases. Its [scale sweep](experiments/gilbreth-nested-scale-sweep.md),
[unified evaluation](experiments/phase-3-unified-evaluation.md) and
[force diagnostic](experiments/act-a3-n50-seed-112-force-diagnostic.md)
belong to that study. They do not establish Purdue B1 performance.
