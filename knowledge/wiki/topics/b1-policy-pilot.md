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

## What a checkpoint can consume

The temporal A1 actor consumes a static inspection view and causal RGB-D and robot histories. Joint position/velocity, verified measured torque and previously applied controller setpoints each carry their own validity. Acquisition time, availability and reset generation determine eligibility at a decision. Missing feedback stays masked. Teacher phase, task success, door identity and simulator truth belong to labels and evaluation.

The default four-second history has 22 recent RGB-D slots plus a static reference, 240 × 384 RGB-D and 241 robot tokens. The standard temporal ACT recipe predicts 12 rows and executes six before replanning.

At 60 Hz, an action specifies a seven-joint target increment. Observation history, prediction horizon and executed chunk length are independently configured. The reader validates the robot identity, preprocessing and timing contract against the saved model. Train-only statistics and source membership travel with the checkpoint. Existing recordings and selected checkpoints remain readable. [[episode-and-dataset-contracts]] · [[learned-policy-stack]]

The general matched A1–A4 benchmark also requires qualified action-specific geometry. The pilot supplies a narrower executable path. Historical selection results and source limitations are in [[../experiments/policy-pilot-results]].

The temporal rollout saves RGB-D and encoder ages at each replan, inference wall time, elapsed wall time between replans and simulated decision timestamps in `trace.npz`. Its report counts simulated gaps and wall-time overruns against the six-action budget. Synchronous simulation waits for computation; real robot deadline performance requires a clock that advances during inference. Current rollout peak angle, contact force and measured torque span inspection and manipulation.

Temporal A1 rollouts use the observed panel normal, supported contact, fingertip separation and measured settling to recognize completion. The evaluator independently scores authorized contact anywhere on the panel, sustained opening, withdrawal and stabilization. The report also retains the prescribed-material score. The historical 0/22 result used the earlier protocol.

For the functional hold the physically measured opening must remain above 80% of the reference and within the configured angular repeatability band over the complete three-second interval. A continuing push can establish controlled opening while the hold is still pending.

## Sensor-only A1 demonstrations

The `demonstrate` mode starts with the ordinary RGB-D inspection. A teacher selects joint increments from the observed material patch, encoder FK and load evidence. It approaches at a bounded speed and uses redundant joints within the calibrated load range. The same admission and stopping checks run for the teacher and learned A1 actor. An A1 release uses encoder FK of the raw joint request and the independently bounded target. Both fingertip faces must retreat, and the acknowledged target must match the preview. Teacher stage labels are available for offline sampling. The rollout records the seven applied arm setpoints within the full robot command and the measured pre-dispatch joint state.

For reachable contact selection, the geometry recipe can set `material_zone_preference` to `nearest_to_parked_tool`. Selection uses encoder FK and ranks measured surface points with clearance for both fingertip faces. Existing independent-view requirements still apply. The teacher uses the configured contact ramp and push load.

At first observed contact the teacher carries the acknowledged joint target into the push. Encoder FK and target FK give the current spring deflection. During confirmed contact the teacher follows the normal component of encoder-measured hand velocity and regulates pressure. The push has a minimum forward pace. During hold that minimum is removed, and withdrawal waits for a complete window of stable observed opening.

The pressure correction uses the configured seven joint stiffnesses and the current tool Jacobian to convert normal force error to a displacement. It applies that correction over the contact monitor's force window and caps the rest-target displacement at the configured compression. The servo reads the latest complete control interval of torque-derived normal load. Contact qualification uses its full independent window. A fresh RGB-D estimate moves the loaded tangent and wrist setpoints continuously over that same window. The normal pressure command keeps its own update rate.

With `reachable_from_parked_tool`, batched URDF IK screens observed candidates at standoff, contact and one standoff distance into a prospective push. The candidate set includes coplanar patches from earlier inspection views that register to the current seed. A tangent-plane grid uses half the two-finger footprint spacing to sample the observed surface. Each candidate is a measured point, and its masks must support both finger faces. The ranking uses the calibrated loaded joint envelope after reserving one control interval and stopping travel. The run retains the initial points, robot state and IK ordering in `initial-joint-reachability.npz`. Per-command swept-volume admission still checks the actual path. Stalled approach or acquisition terminates the demonstration.

Use `reference-trial` twice in separate processes with the same physics, setup and condition, then pair their output directories with `scripts/pair_pilot_reference.py`. Supply a qualified pair through `--expert-reference` to score a demonstration. Sensor execution also runs without a reference for diagnosis. The official physical opening score uses a sustained fraction of the independent reference. The reference pair, demonstration review and frozen panel all require measured, passing continuations of at least two seconds followed by four seconds. Missing or shortened windows leave the episode ineligible. Set `ISAAC_PHYSICS_PROFILE=newton_steel_native` to exercise the Steel solver with OVRTX head cameras; `isaacsim_physx` selects the PhysX implementation.

Run `scripts/prepare_sensor_a1.py ATTEMPT_DIR ... --output NEW_DIR` with the CUDA training Python. It reviews each attempt, retains the rejection reason, and prepares eligible applied joint targets from qualified teacher recordings. Push and hold labels require independent loaded contact at the corresponding control time. The resulting `manifest.json` uses the frozen corpus family splits. A directory containing only failed attempts yields a review and zero training examples. For a train or development attempt, run `scripts/verify_sensor_a1_inputs.py RECORDING --output RESULT.json` on CUDA to replay its actual sensor and acknowledgement events. It compares the live and offline histories, frame IDs, timestamps, masks and pixels at periodic decisions and phase transitions. Extra camera captures used for perception retain their own timestamps and leave the temporal camera sampling clock unchanged.

Physically identical lighting variants can reuse paired references when the reset seed, setup, backend and measured dynamics match. For declared POSE, DYN and COMPOUND trials a positive, repeatable complete reference can score a stress case below the nominal 45-degree asset admission threshold. Invalid pairs remain unresolved. [[../decisions/visuoproprioceptive-generalization-benchmark|Evaluation conditions]]

For the independent probe, `maintain_hold_lead` retains the material-following lead at push exit while the pressure loop regulates support. The default position hold blends that lead away. Both repeats and their scored robot trial must use the same setup.

## Prospective evaluation of a selected temporal A1 policy

In the pilot protocol each condition can specify `door_translation_xy_m`, `door_mass_scale`, `door_hinge_damping` and `lighting_scale`. Translation moves the frame, panel, attached handle and fixed world anchor before physics starts. Matched physical references include the applied translation and dynamics. The actor receives their effects through its sensors.

After selecting the checkpoint on development doors, use `scripts/a1_policy_panel.py freeze` with the protocol, checkpoint, setup, operational recipe, camera physics profile and a new output path. The protocol's `evaluation_panel` declares the reset seed and physical or visual perturbation for every named case. The freeze checks 20 distinct conditions per evaluated door and tier, including GEO and COMPOUND on all seven sealed identities. Use identical deployment source and relative input paths across workers. The frozen record binds the weights, preprocessing and execution code, calibration, perception weights and background observations.

Use the frozen protocol for each independent reference and ordinary temporal ACT rollout. Place each learned attempt under `RESULTS/asset_id/condition`. Run `scripts/a1_policy_panel.py report --protocol FROZEN --results-root RESULTS --output REPORT` for the per-door counts, Wilson intervals among evaluated trials, stop failures, refusals, timeouts and first unmet milestone. Missing and interrupted cases retain their planned denominator. A door-balanced rate becomes available once every case in that tier has been scored.
