# Pilot commands and temporal observations

## Choose a workflow

Run from the source checkout. The pilot uses training and development identities selected by an explicit protocol. Keep raw/source files and use a fresh writable output for new evaluations.

| Workflow | Entry point and inputs |
|---|---|
| Audit, prepare, index, materialize, train or evaluate matched pilot data | `scripts/pilot_offline.py MODE --protocol configs/b1_learned_pilot.json --root PILOT_ROOT`. Select one audit recording with `audit --episode-id EPISODE_ID`. Use `evaluate --checkpoints-root TRAINING_DIR --selection-protocol configs/b1_pilot_selection.json` for the frozen development selection metrics. |
| Collect, qualify, replay or roll out in the calibrated simulator | `scripts/isaac-run.sh scripts/pilot_physics.py MODE --help`. Supply the protocol, prepared asset root and mode-specific inputs. The default is Isaac Sim PhysX for these calibrations. |
| Train/resume temporal ACT-A1 | `scripts/train_temporal_act.py --manifest MANIFEST --output NEW_RUN`. The manifest selects admitted sources. Pass `--resume RUN/resume.pt` to continue with the same observation and robot contracts. For legacy resume files, keep the matching `checkpoint-STEP.pt` beside the resume file. |
| Review temporal recordings or compare prepared loading and inference | `scripts/verify_temporal_collection.py --help` and `scripts/benchmark_temporal_pipeline.py --source RAW --prepared PREPARED --output NEW_RUN`. The latter compares the same captured inputs. |
| Check operational coverage and stopping | Run `scripts/isaac-run.sh scripts/pilot_workspace_survey.py --help` for the configured survey assets and views. The initial opening must lie within the prepared door’s mechanical range. `scripts/verify_pilot_dynamics.py` and `scripts/verify_loaded_stop.py` measure robot response. `scripts/analyze_loaded_stop.py` scores complete loaded and unloaded trials using the limits in their saved protocol. Early traces without a protocol use the original limits. |

Only `replay` takes `--recording` and `--space` together to select saved A1 or
A2 labels. For `rollout`, supply `--family` and `--operational-recipe`. Select
a learned `--checkpoint` that determines the action space or an ACT A1
`--reference-recording` for a diagnostic. A separate `--expert-reference`
provides independent scoring for `rollout` or `demonstrate`.

## What a checkpoint can consume

The temporal A1 actor consumes a static inspection view and causal RGB-D and robot histories. Joint position/velocity, verified measured torque and previously applied controller setpoints each carry their own validity. Acquisition time, availability and reset generation determine eligibility at a decision. Missing feedback stays masked. Teacher phase, task success, door identity and simulator truth belong to labels and evaluation.

The default four-second history has 22 recent RGB-D slots plus a static reference, 240 × 384 RGB-D and 241 robot tokens. The standard temporal ACT recipe predicts 12 rows and executes six before replanning.

At 60 Hz, an action specifies a seven-joint target increment. Observation history, prediction horizon and executed chunk length are independently configured. The reader validates the robot identity, preprocessing and timing contract against the saved model. Train-only statistics and source membership travel with the checkpoint. Existing recordings and selected checkpoints remain readable. [Episode and Dataset Contracts](episode-and-dataset-contracts.md) · [Learned Policy Stack](learned-policy-stack.md)

The general matched A1–A4 benchmark also requires qualified action-specific geometry. The pilot supplies a narrower executable path. Historical selection results and source limitations are in [Learned policy pilots and demonstration audit](../experiments/policy-pilot-results.md).

The temporal rollout saves RGB-D and encoder ages at each replan, inference wall time, elapsed wall time between replans and simulated decision timestamps in `trace.npz`. Its report counts simulated gaps and wall-time overruns against the six-action budget. Synchronous simulation waits for computation. Real robot deadline performance requires a clock that advances during inference. Current rollout peak angle, contact force and measured torque span inspection and manipulation.

Temporal A1 rollouts use the observed panel normal, supported contact, fingertip separation and measured settling to recognize completion. The evaluator independently scores authorized contact anywhere on the panel, sustained opening, withdrawal and stabilization. The report also retains the prescribed-material score. A counterfactual replay with identical sensor events checks requested joints, delivered targets and the observed stop with evaluator fields absent, reporting a closed door, or reporting success. The historical 0/22 result used the earlier protocol.

The original A1 score requires a loaded opening above 80% of the reference with at most 0.5° of movement across the entire three-second hold. An ordinary recipe can select `retained_opening_hold` with its fixed `observed_hold_goal_deg`. This requires three continuous seconds of supported opening. At withdrawal, excursion over the last 0.5 s must be within 0.5°, the motion band already used for settling. The panel may open farther earlier in the hold. The teacher and observed completion monitor use RGB-D rotation and the existing goal hysteresis. The independent score requires the minimum physical opening through withdrawal and stabilization, a commanded retreat with at least 1 cm of actual hand withdrawal, separation and both stop checks for demonstration admission. Each new score identifies the hold criterion. The stricter historical reports retain their original verdicts.

For the single checkpoint that controls every stage, use the separate
[full-task ACT workflow](full-task-a1.md). The temporal models on this page
also support staged controllers and diagnostic handoffs.

## Sensor demonstration admission

Use `pilot_physics.py demonstrate` for an ordinary sensor teacher. After
RGB-D inspection it selects commands using the observed patch, encoder
kinematics and load evidence. It shares the actor's motion and stop checks.
Keep the seven applied targets, measured pre-dispatch encoders, command
source, phase and evaluator trace. At release, both requested and bounded
targets must retreat at both fingers and the receipt must match the preview.

Use `reference-trial` twice in separate processes with the same physics, setup and condition, then pair their output directories with `scripts/pair_pilot_reference.py`. Supply a qualified pair through `--expert-reference` to score a demonstration. Sensor execution also runs without a reference for diagnosis. The official physical opening score uses a sustained fraction of the independent reference. The reference pair, demonstration review and frozen panel all require measured, passing continuations of at least two seconds followed by four seconds. Missing or shortened windows leave the episode ineligible. Set `ISAAC_PHYSICS_PROFILE=newton_steel_native` to exercise the Steel solver with OVRTX head cameras. `isaacsim_physx` selects the PhysX implementation.

Run `scripts/prepare_sensor_a1.py ATTEMPT_DIR ... --output NEW_DIR` with the CUDA training Python. It reviews each attempt, retains the rejection reason, and prepares eligible applied joint targets from qualified teacher recordings. Push and hold labels require independent loaded contact at the corresponding control time. The resulting `manifest.json` uses the frozen corpus family splits. A directory containing only failed attempts yields a review and zero training examples. For a train or development attempt, run `scripts/verify_sensor_a1_inputs.py RECORDING --output RESULT.json` on CUDA to replay its actual sensor and acknowledgement events. It compares the live and offline histories, frame IDs, timestamps, masks and pixels at periodic decisions and phase transitions. It also prepares a diagnostic store with no eligible training rows and checks every A1 label against separately recorded full-robot encoders and applied setpoints. Extra camera captures used for perception retain their own timestamps and leave the temporal camera sampling clock unchanged.

| Intake choice | Eligible supervision |
|---|---|
| Ordinary default | Qualified teacher demonstrations. Failed attempts retain reasons. A review may yield zero examples. |
| `--allow-corrections` | Training doors only. Require observed and independently scored mixed completion, a single agreed actor transition and both stops. Only teacher commands after the switch supply targets. |
| `--approach-only` | Continuous acquisition through confirmed contact, ending before the first push. A later failure can leave this prefix useful if independent and observed contact, synchronized commands, safety and both stops pass. Exclude windows crossing the handoff. |
| `--supported-push-only` | First teacher push, including a takeover, with sustained opening gain and continuous observed and physical support through the following interval. Stop at the first interruption and omit the unsupported tail. |

Evaluator measurements assign masks offline. They cannot supply actor features.
Specialist prefixes, mixed cycles and saved-state diagnostics stay outside
ordinary autonomous success. Preserve the original score and recording.

## Staged policies and diagnostics

| Operation | How to use it |
|---|---|
| Approach | `train_joint_approach.py --phase setpoint` fits applied positions. `--phase increment` fits changes in acknowledged targets. The causal filter resets between recordings and selects bandwidth by holding out entire recordings. Use `--joint-approach-checkpoint` with a learned push. |
| Push | [Temporal checkpoint switching](learned-policy-stack.md#sensor-only-a1-approach-and-push) uses fresh contact. Pair every `--late-push-checkpoint` with a strictly increasing `--late-push-turn-deg`. Preserve per-command actor identity. |
| Distillation | Repeat `--source ROLLOUT DONOR` in `distill_a1_late_push.py --parent PARENT --output NEW_DIR` for qualified training-door rollouts. Fit the action head on CUDA with equal source weight and a separated time block for regularization. |
| Withdrawal | `train_joint_release.py prepare MANIFEST CLIPS.npz`, then `train_joint_release.py fit CLIPS.npz RELEASE.json` on CUDA. Add `--frame-output FRAME.json` and `--frame FRAME.json` respectively for panel-relative withdrawal. Use `--release-checkpoint` with a learned push. |
| Corrective teaching | On training doors use `--teacher-at-approach-gap-m`, `--teacher-after-contact-s` or `--teacher-at-turn-deg`. Loss of observed support restarts the contact timer. Confirm the handoff against recorded commands. |
| Replay a prefix | Pair `--reference-prefix-recording` with `--reference-prefix-commands` in multiples of six for a matched asset, condition and seed. Use only the contiguous admitted prefix. Each command passes live admission before the irreversible handoff to ACT. |
| Diagnose acquisition | `--observed-ik-approach` hands off to the learned push after 0.30 s of continuous observed contact. Any re-anchoring must keep both projected finger covers on the patch. This hybrid is excluded from model selection. |
| Compare captures | `compare_a1_lighting.py DIMMER BRIGHTER` compares recorded conditions. Set the dome intensity before scene import. For camera timing use `replay_a1_panel_motion.py RECORDING --operational-recipe RECIPE --output NEW_DIR` with Steel, CUDA, calibration and local weights. |

Temporal training uses four windows per door, phase and recording draw by
default. `--windows-per-draw 1` makes separate draws. With `--tracking-residual`,
all predictions use the same last acknowledged setpoint minus encoder offset.
`--tool-axis-loss-urdf` adds a kinematic imitation term on executed rows.
Keep the observation recipe, horizon and robot contract with each checkpoint.

## Interpreting operational recipes

In the operational recipe, `geometry_clock` selects `synchronous_simulation` (the default) or `measured_processing_delay`. In delay mode the perception worker is warmed before acquisition. Physics continues while RGB-D processing runs. The queue charges measured processing time to simulated availability, preserves the prescribed stationary inspection frames in capture order, replaces ordinary waiting frames when busy, and retains capture times for freshness checks. After the final inspection waypoint the delayed A1 actor can wait parked for up to `inspection_geometry_wait_s` (bounded by the episode horizon), with physics, sensors and stop checks running, until valid material support arrives. Both modes keep the same physical scoring reference. Each new recording includes its reset seed, lighting condition, physics backend and geometry clock. A control period on the simulator clock alone establishes no wall-time deadline.

| Decision | Relevant controls and limits |
|---|---|
| Material acquisition | `material_zone_preference` can screen reach from the parked tool or favor fingertip clearance. Keep the calibrated IK, ownership and swept-motion checks. See [geometry and timing](shared-door-perception.md#observed-geometry-and-timing). |
| Contact observations | `contact_geometry_inference_period_s` can request faster captures under support. `point2pose_controls.renewal_reference_batches` limits active reference points. `use_measured_pair_heading` estimates rotation from matched 3D material points. |
| Joint motion | `--calibrated-push-posture` uses redundant joint motion within calibrated travel. `recover_loaded_encoder_drift` responds to measured drift. `pace_loaded_tracking` bounds how far the target can lead the hand. `restore_paced_tool_pose` defaults on. `preserve_loaded_pad_motion` changes how the remaining motion is allocated. |
| Wrist | `--align-learned-tool contact` applies only under contact. The bare flag also shapes approach. `align_paced_wrist` checks the final target. `follow_observed_panel_turn` estimates yaw rate from continuous measured support and accepts a `when_lagging` mode. `support_weak_load` requires wrist alignment. |
| Teacher push | `resolve_acquisition_tangent`, `resolve_loaded_tangent`, `follow_loaded_normal` and `align_contact_normal` control patch and wrist tracking. `increment_loaded_setpoint` changes the IK anchor. `observed_push_pace_deg_s` sets angular pace. |
| Teacher load and hold | `windowed_pressure_feedback` uses the contact window. A null `interval_normal_estimate_n` means unavailable. `estimated_settling_force_n`, `use_settling_admittance`, `match_settling_normal` and `match_push_normal` govern preload and normal displacement. Count a ramp only under the declared `count_observed_hold_ramp` criterion. |
| Retreat | Teacher options include `anchored_release`, `trapezoidal_withdrawal`, `withdrawal_s` and `withdrawal_distance_m`. Panel-relative learned withdrawal can use `track_measured_withdrawal` and `compensate_withdrawal_preload`. A coast forecast alone never proves completion. |

The [staged experiment](../experiments/a1-contact-plateau.md) records the
evaluated bundles and transfer results. Older command examples and full
ablation notes are available at `2e04549:knowledge/wiki/topics/b1-policy-pilot.md`.

## Archived development pilot

`configs/a1_frozen_development_pilot.json` declares the six development doors, centered placement, 90% dome lighting and reset seed 6200. This one-seed pilot uses the original shared bundle in synchronous native Steel. It does not take part in formal checkpoint selection or sealed evaluation.

From the checkout with the archived two-door bundle installed, run
`python scripts/a1_frozen_development.py validate` to verify the case list.
Use `scripts/isaac-run.sh scripts/a1_frozen_development.py score RECORDING_DIRECTORY`
for a retained rollout. The archived evaluator reads the passive control rows and HDF5
commands. A missing independent reference leaves the loaded-hold verdict unavailable.
The original campaign launcher is preserved at Git revision `2e04549`.

Set `CUDA_HOME` to the installed toolkit used by the host's Point2Pose runtime when its compiler is outside `PATH`. Include the toolkit's compatible host compiler on `PATH` for a cold kernel build. PyCUDA queries `nvcc` before using its compiled kernel cache.

## Prospective temporal evaluation

This workflow is for a future selected temporal policy. The revision 13
simulation comparison did not open the sealed set.

In the pilot protocol each condition can specify `door_translation_xy_m`, `door_mass_scale`, `door_hinge_damping` and `lighting_scale`. Translation moves the frame, panel, attached handle and fixed world anchor before physics starts. Matched physical references include the applied translation and dynamics. The actor receives their effects through its sensors.

Before candidate rollouts, declare the six development doors and their named conditions in `evaluation_panel`, the five seeds in `training_seeds`, and set `a1_development_selection` to true. Run each ordinary temporal ACT checkpoint with an independent reference. Store its reports under `RESULTS/asset_id/condition`. Each candidate in the JSON list passed to `scripts/a1_policy_panel.py select --candidates LIST --manifest MANIFEST` names a `checkpoint` and a `results_root`. The command also takes the development protocol, setup, operational recipe, physics profile and output path. It verifies the weights' seed and recorded training source membership. It ranks complete paired results by safety, door-balanced success and then controlled fraction of the matched reference. It retains refusals, missing cases and the best result for each seed. An incomplete panel, unsafe winner, or zero successes leaves selection open.

Use `scripts/a1_policy_panel.py freeze --selection RESULT` with the sealed protocol, selected checkpoint, setup, operational recipe, camera physics profile and a new output path. The protocol's `evaluation_panel` declares the reset seed and physical or visual perturbation for every named case. The freeze checks 20 distinct conditions per evaluated door and tier, including GEO and COMPOUND on all seven sealed identities. Use identical deployment source and relative input paths across workers. The frozen record binds the weights, preprocessing and execution code, calibration, perception weights and background observations.

Use the frozen protocol for each independent reference and ordinary temporal ACT rollout. Place each learned attempt under `RESULTS/asset_id/condition`. Run `scripts/a1_policy_panel.py report --protocol FROZEN --results-root RESULTS --output REPORT` for the per-door counts, Wilson intervals among evaluated trials, stop failures, refusals, timeouts and first unmet milestone. Missing and interrupted cases retain their planned denominator. A door-balanced rate becomes available once every case in that tier has been scored.
