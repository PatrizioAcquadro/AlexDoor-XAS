# AlexDoor-XAS

AlexDoor-XAS is a simulation benchmark for learning to push open unfamiliar doors. Does a policy generalize better when it commands the robot’s joints, moves the tool through space, or describes motion relative to the door?

**The current learned baseline completed 15 of 20 simulated trials on two training doors.** The eight-way comparison on unseen doors remains open. [Project status](knowledge/wiki/status.md) · [Trial results and five failures](knowledge/wiki/experiments/a1-full-act.md) · [Technical wiki](knowledge/wiki/index.md)

A fixed-base Purdue Alex003 starts in front of a closed, unlatched door. It must approach the panel, push with the fingertips of its closed WSG32/UMI v1 gripper, hold the door open, then withdraw and stabilize.

![Alex003’s head-camera view as its right gripper approaches the closed door, pushes it open, holds it, withdraws and settles](.github/media/alex003-qualified-teacher.gif)

**Qualified teacher demonstration, shown at 4× speed.** In training run D1-H+ (N01), Alex003 achieved 51.9° of controlled opening and held the door for three simulated seconds. Its fingertips cleared the panel by 2.9 cm at the end of release, and the arm stabilized. [Whole-cycle qualification results](knowledge/wiki/experiments/observed-cycle-collection.md#whole-cycle-training-conditions)

## Planned comparison

The study will pair four ways to command the arm with two imitation-learning methods, **Action Chunking with Transformers (ACT)** and **Diffusion Policy**. The protocol holds the demonstrations, training budget and observation history fixed across all eight pairings. [ACT](https://tonyzhaozh.github.io/aloha/) · [Diffusion Policy](https://diffusion-policy.cs.columbia.edu/)

| Action space | What the policy commands |
|---|---|
| **A1 · Joint motion** | A change in target angle for each of the seven right-arm joints. |
| **A2 · Tool motion in the world** | A change in fingertip tool position and orientation, expressed in world coordinates. Inverse kinematics maps it to joint commands. |
| **A3 · Tool motion relative to the hinge** | The same six components as A2, expressed in an estimated frame fixed at the hinge. |
| **A4 · Motion with the panel** | A sequence of approach, contact, push, hold and release segments. Each specifies a tool pose in the moving panel frame, a change in opening angle and a duration. |

Each policy receives head-mounted ZED X Mini RGB and depth images, a depth-validity mask, and arm and neck joint measurements. It must infer the door’s motion from these observations. The evaluator can read the simulated door angle and scores sustained opening against an expert reference for each door and condition, subject to contact and release requirements. [Action definitions](knowledge/wiki/topics/action-representations-and-adapters.md) · [Evaluation protocol](knowledge/wiki/implementation_phases/phase-7-training-and-generalization-evaluation.md)

## Results so far

| Experiment | Measured outcome |
|---|---|
| Door qualification | **32 doors across 12 families** have simulated expert references. Whole families stay in one split, giving 19 training doors, six development doors and seven sealed test doors. [Corpus manifest](datasets/doors/b1/corpus.json) |
| Teacher acting from observations | **17 of 36 training conditions qualified** for a complete cycle. Four doors had nine conditions each. D1 qualified in eight, D2 in all nine, and D3 and D4 in none. [Collection results](knowledge/wiki/experiments/observed-cycle-collection.md) |
| One ACT for the full A1 cycle | **6/10 on D1 and 9/10 on D2** with the same checkpoint. Every recognized finish included an unloaded, clear hand and a settled door. All 20 trials passed both stop checks. [Revision 13 protocol and evidence](knowledge/wiki/experiments/a1-full-act.md) |
| Transfer of an earlier staged A1 controller | **7/11** on two training doors and **0/6** on development doors. Five development trials failed and one was unavailable. [Transfer study](knowledge/wiki/experiments/a1-contact-plateau.md#diagnosing-the-six-door-frozen-pilot) |

Revision 13 measures open-and-clear repeatability in synchronous Steel simulation.
It has no held-out score. The planned comparison requires a matched demonstration
dataset, independent loaded-hold references and qualified geometry for A3 and A4.
The seven test doors remain sealed. Physical robot execution is unqualified.
[Earlier pilot outcomes](knowledge/wiki/experiments/policy-pilot-results.md)

## Try it from a clone

The quickest check verifies the tracked door records and their split. It needs Python 3.11+ and NumPy. Run it from the repository root.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install 'numpy>=1.24'
python scripts/verify_door_corpus.py
```

The command prints JSON with `"status": "pass"`, `"doors": 32` and `"scope": "tracked_records_only"`. Simulator runs also need the local robot, camera and prepared door assets. Recordings and model weights are stored separately. [Dataset layout](datasets/README.md)

## Run a simulator diagnostic

On the configured RTX workstation, check the selected PhysX runtime, CUDA and
external Alex assets first.

```bash
scripts/isaac-run.sh scripts/check_env.py
```

The launcher selects PhysX for commissioning and pilot diagnostics, Steel
with Warp for standard collection and qualification, and Steel with OVRTX
for D4 observed collection. The frozen A1 study also used OVRTX. The PhysX
preflight does not check the separate Steel installation. See
[runtime selection and installation](knowledge/wiki/topics/purdue-b1-robot-and-contact.md#install-the-native-b1-runtime)
for the required local assets and overrides.

With the native runtime and converted assets installed, run the two-cycle check on the 4° fixture.

```bash
scripts/isaac-run.sh scripts/qualify_door.py \
  --asset-id psx-interior-wood-002-02e442c --condition nominal \
  --diagnostic --bounded-diagnostic configs/purdue_b1_bounded_diagnostic.json \
  --output-root outputs/generated/native-evaluation-check
```

Look for `report.json` in the timestamped results directory printed by the command. A passing diagnostic exits with code 0 and reports `out_of_domain` because the fixture limits travel to 4°, below the 45° door qualification threshold. [Fixture and recording commands](knowledge/wiki/topics/purdue-b1-robot-and-contact.md#repeat-the-bounded-b1-diagnostic)

## Development checks

For the portable numerical tests, use a separate environment such as the
one created above. These commands match the CPU test environment in CI.
The test suite reads source from this checkout.

```bash
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e '.[dev,diffusion]'
ruff check src scripts tests
ruff format --check src scripts tests
python -m pytest -q tests/unit
python -m build
```

[CI](.github/workflows/ci.yml) also syntax-checks the shell launchers, runs
the unit suite on Python 3.11 and 3.12, and imports the built wheel outside
the checkout with only its declared dependencies. Simulator libraries, Alex,
PyTorch and CUDA are supplied by the execution environment.

Run `tests/gpu` and `tests/integration` on a configured CUDA workstation
with the external robot and [perception dependencies](knowledge/wiki/topics/perception-model-setup.md).
When pytest and Diffusers are available to the selected runtime, use
`scripts/isaac-run.sh -m pytest -q tests/gpu tests/integration`. Keep test
dependencies outside the shared Isaac installation.

## Work with the project

| Goal | Start here |
|---|---|
| Record a simulation episode | [Standard RGB-D collection](scripts/collect_perception.py) · [D4 observed collection](scripts/collect_d4_observed.py) |
| Inspect a recording or diagnose perception | [Perception setup and commands](knowledge/wiki/topics/perception-model-setup.md#supported-diagnostics) · [Episode format](knowledge/wiki/topics/episode-and-dataset-contracts.md) |
| Understand or extend the single ACT controller | [Data and checkpoint lineage](knowledge/wiki/topics/full-task-a1.md) · [Frozen baseline and media](knowledge/wiki/experiments/a1-full-act.md#frozen-a1-simulation-baseline-and-demonstration) |
| Train a pilot, replay a checkpoint or run a closed-loop evaluation | [Pilot commands](knowledge/wiki/topics/b1-policy-pilot.md) · [Cluster training](knowledge/wiki/topics/cluster-training.md) |
| Navigate the code or locate a result | [Architecture and entry points](knowledge/wiki/topics/system-architecture.md) · [Output and evidence storage](outputs/README.md) · [Wiki index](knowledge/wiki/index.md) |

## License and asset credits

The project code is proprietary. A license grant requires a separate license file or written agreement. Door assets retain their individual terms. The demonstration uses Door 1 from Shakya Sidd’s *3 Doors with Animations*, adapted for closed, unlatched simulation under CC BY 4.0. [Original model](https://sketchfab.com/3d-models/3-doors-with-animations-88abf40577494c0c8759c9652e7749da) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · [Asset record](datasets/doors/b1/animated-door-1-88abf40/candidate.json)
