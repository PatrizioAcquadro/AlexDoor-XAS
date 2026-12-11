# System Architecture

AlexDoor-XAS maintains the B1 Purdue manipulation software and the reusable
components needed for A1–A4 × ACT/Diffusion. The commissioned simulator is
`AlexDoor-DoorPush-Purdue-v0`: fixed-base Alex003, WSG32/UMI v1 and head ZED RGB-D.
The external Alex package owns robot/camera assets and factories. No repository
command controls physical hardware. [Status](../status.md) owns qualification state.

## Maintained capabilities and consumers

| Capability | Current or planned consumer | Canonical entry points |
|---|---|---|
| Runtime, control and sensing | Expert qualification, recording and future observed execution | `DoorPushPurdueEnv`; `scripts/verify_purdue_runtime.py`; [Purdue B1 Robot and Contact Contract](purdue-b1-robot-and-contact.md) |
| Door preparation and qualification | Frozen corpus and future admitted assets | `scripts/prepare_doors.py`, `scripts/qualify_door.py`, `scripts/verify_door_preparation.py`; [Phase 5](../implementation_phases/phase-5-door-corpus-and-qualification.md) |
| Synthetic setup and corpus verification | Runtime regressions and source/record admission | `scripts/verify_synthetic_setup.py`, `scripts/verify_door_corpus.py`; [Phase 4](../implementation_phases/phase-4-robot-and-task-configuration.md) |
| Environment preflight | Workstation setup and diagnostics | `scripts/check_env.py`; project README |
| Persistent observed perception | Static inspection, serial replay, continuous publication and future provider qualification | `PerceptionSession`, `SessionProvider`, `session_provider`; [Shared Door Perception](shared-door-perception.md) |
| Explicit model/scan diagnostics | Development of perception and reading existing engineering recordings | `scripts/perception.py`; [Selected perception resources](perception-model-setup.md) |
| Engineering recording | Reusable train/development RGB-D and future qualified demonstration acquisition | `scripts/collect_perception.py`, `B1Writer`, `ExpertRecorder`; [Episode and Dataset Contracts](episode-and-dataset-contracts.md) |
| Matched B1 data and normalization | Planned Phase 6.2 and training | `prepare_recording`, `export_dataset`, `B1Dataset`, `load_b1_data`; [Episode and Dataset Contracts](episode-and-dataset-contracts.md) |
| ACT/Diffusion and checkpoint continuation | Planned Phase 7 training and inference | Family tensor trainers, `B1Policy`; [Learned Policy Stack](learned-policy-stack.md), [Official NVIDIA Cluster Training](cluster-training.md) |
| A1–A4 execution and labeled replay | Future qualified provider integration and numerical regressions | `ActionAdapter`, `B1Observer`, `PurdueIO`, `B1Runner`, `MatchedReplay`; [Action Representations and Adapters](action-representations-and-adapters.md) |
| Guarded observed teacher collection | D3 material-motion research, D4 hold/release studies and native Steel component diagnostics | `scripts/pilot_physics.py collect`, `scripts/collect_d4_observed.py`. The D4 collector uses native Newton Steel with OVRTX. [Observed teacher collection and contact](../experiments/observed-cycle-collection.md) |
| Offline pilot, checkpoint evaluation and closed-loop replay | A1/A2 pilot, temporal ACT and readers for saved training runs | `scripts/pilot_offline.py`, `scripts/train_temporal_act.py`, `scripts/pilot_physics.py`; [Pilot commands and temporal observations](b1-policy-pilot.md) |
| Full-task ACT | Training-door experiments and revision 13 evidence | [Dataset, training, execution and scoring](full-task-a1.md) |
| Staged A1 | Sensor-teacher intake, corrections, diagnostic replay and future selection | [Pilot guide](b1-policy-pilot.md) and `scripts/a1_policy_panel.py` |
| Calibration and performance | Working-envelope and stop verification, backend selection and data-loading costs | `scripts/pilot_workspace_survey.py`, `scripts/verify_loaded_stop.py`, `scripts/verify_pilot_dynamics.py`, `scripts/analyze_loaded_stop.py`, `scripts/benchmark_temporal_pipeline.py`; [Paired Physics Backend Benchmarks](paired-physics-benchmarks.md) |
| Independent metrics and evidence readers | Saved-result interpretation and future qualification | `perception.evaluation`, diagnostic metrics/target transport; [experiment findings](../experiments/b1-perception-findings.md) |

The pilot CLI validates mode and case selection before starting the simulator.
[Rollout execution](../../../src/alexdoor_xas/policies/pilot_rollout.py)
creates the selected policy and observers, records measured commands and keeps
the physical evaluator separate. Recording and reporting share the same
classification of demonstrations, diagnostics and ordinary learned attempts.

Use `session_provider` for observed perception. Geometry-only callers use
`ScanMemory`. Qualification, offline replay and planned learned consumers
share the same observation contracts.

## Observation, control and evaluation boundaries

Captured observations contain synchronized RGB, metric optical-axis depth,
validity, seven-arm/two-neck joint positions/velocities, camera calibration/FK,
frame IDs and acquisition times. The environment's Gym tensor is the 18 joint
values; B1 image/history encoding belongs to the provider/observer boundary.
Runtime metadata, asset identity, teacher commands and evaluator door truth never
become policy features or geometry observations.

The policy chooses an action; adapters transform it; the common controller
executes it; the monitor can stop. Truth-based expert/evaluator and legacy stop
diagnostics are separate. RGB-D cannot certify load, tangential force or actuator
feedback. Observed admission requires its explicit geometry, uncertainty,
continuous-sweep and stop/load contracts; missing bounds remain unavailable.
See [Shared Door Perception](shared-door-perception.md) and [Purdue B1 Robot and Contact Contract](purdue-b1-robot-and-contact.md).

Prepared-door geometry supplies the scripted expert's material trajectory and
physical bounds, never learned observations. Preparation includes the task floor;
qualification needs valid sustained hold/release independently of maximum angle.
Promotion stages dependencies and publishes `prepared.json` last, preserving the
candidate on failure. The frozen corpus selects recording identities but does not
replace episode admission or train-only normalization. Detailed rules belong to
[Phase 5](../implementation_phases/phase-5-door-corpus-and-qualification.md).

## Storage and verification

Tracked door records and ignored prepared payloads share `datasets/doors/b1/`.
Engineering recordings live in `datasets/recordings/b1/`; all 50 engineering-v2
episodes are retained. Local model weights/isolated runtimes live in ignored
`models/`; setup belongs to [Selected perception resources](perception-model-setup.md). New work uses
`outputs/generated/`, durable evidence `outputs/evidence/`, and runtime/expert
verification `~/.cache/alexdoor-xas/`. The repository storage guides own relocation,
removal and recovery pointers. Git cannot recover removed ignored payloads.

B0 orchestration/data/scenes, `phase2.v2` data APIs, standalone `v3` loaders and
rejected perception variants are retired. Historical source is available at
`097d578` or the revision named by each experiment; obsolete launchers use that
revision. Maintain readers needed by retained evidence, not new writers for
retired formats. `knowledge/raw` remains user-owned.

CI checks Ruff, portable unit tests on Python 3.11/3.12, wheel/sdist construction
and installed-wheel imports outside the checkout. Local GPU/integration checks
cover the external runtime boundaries. The README owns commands; tests establish
software behavior, not perception quality, hardware safety or learned success.
