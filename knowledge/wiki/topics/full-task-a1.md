# Full-task A1 data, training and execution

The [revision 13 experiment](../experiments/a1-full-act.md) fixes one deployed
policy and its evaluator. Use its local archive for exact comparisons. A clean
checkout supplies the reusable tools. Recordings, weights, calibrated recipes,
prepared scenes and the external Alex and native Steel runtimes are separate.

## Build the training data

Run these commands from the source checkout with `src` importable. Use fresh
output locations. Arguments in uppercase stand for paths. Use the matching
recording hosts for raw inputs and the [CUDA training environment](cluster-training.md)
for fitting.

| Stage | Entry point under `scripts/` | Contract |
|---|---|---|
| Review | `prepare_full_a1.py ROOT ... --output AUDIT` | Export numeric measurements and applied targets. For historical data use `--historical` and intersect stored eligibility with current teacher eligibility. |
| Combine | `index_full_a1.py AUDIT ... --output DATASET` | Merge identical trajectories before splitting. A reserved episode name or parent on any copy keeps the trajectory in validation, independent of input order. Use `--cluster` for the historical source comparison. |
| Recover context | `extract_full_a1_geometry.py MANIFEST HOST GEOMETRY.npz`, then `context_full_a1.py DATASET CONTEXT.npz GEOMETRY.npz ...` | Align measured poses on the 60 Hz command clock. A missing observation stays masked. |
| Train | `torchrun --standalone --nproc-per-node=1 scripts/train_full_a1.py --data DATASET --context CONTEXT.npz --output RUN` | Fit v2. Balance doors and supervision groups, reserve additional complete geometry recordings and compute statistics from train starts only. Use `--benchmark` before scaling. |
| Review autonomous donors | `prepare_full_a1_distillation.py ROOT INVENTORY DONORS` | Admit ordinary training-door successes with continuous learned commands, observed and independent completion, both stops and no violations. Exclude the original matched comparison pair. |

Teacher data and autonomous donors have separate admission paths. A qualified
takeover contributes only teacher labels after the switch. Otherwise only
independently admitted approach and supported push masks supervise partial
recordings. Learner commands may supply acknowledged history. A failed push
cannot qualify withdrawal. See [sensor intake](b1-policy-pilot.md#sensor-demonstration-admission).

At each tick the A1 action is applied arm target minus measured position.
Subtract the previous target's deflection to learn an increment. At dispatch
add back the last acknowledged target minus the new measured position.
Twelve-row windows may span real phase transitions. Only an actual recording
end permits padding. Inspection, errors and unsupported rows cannot become
targets. Arm position and velocity, acknowledged deflection, lags of 6, 30,
120 and 240 ticks, pooled inspection depth and measured geometry carry no
door ID, teacher stage, future sample or evaluator truth.

## Checkpoint lineage

Each step below takes `--data DONORS --parent CHECKPOINT --output DESTINATION`.
Use CUDA. The dataset routines in [dataset/full_a1.py](../../../src/alexdoor_xas/dataset/full_a1.py)
check robot identity, duplicate trajectories, the four reserved recordings
and training coverage on both doors. Export donors into a new directory so
excluded recordings cannot survive from an earlier export. Distillation
needs 48 consecutive ticks per validation recording for its feedback check.
[Full-task training](../../../src/alexdoor_xas/policies/act/full_a1_training.py)
owns the global batch of 512, seed 9217, demonstration sampling and masked
trajectory loss. The loss also penalizes first-row error and accumulated drift.

| Tool | Input → output | Purpose |
|---|---|---|
| `distill_full_a1.py` | v2 → v3 | Learn feedback from complete autonomous trajectories with controlled receipt perturbations. |
| `train_posture_act.py` | v3 → v4 | Learn a local posture embedding from the previous targets, initial patch offset and measured normal. The nearest 24 centroids provide posture context without ordered action lookup. |
| `fit_act_pressure.py` | v4 → v5 | Add `--forces FORCES.npz` with one estimated load per source tick. Fit a pressure value per token. |
| `fit_act_start.py` | v5 → v6 | Estimate a patch prior from repeated starts. Only the initial embedding is smoothed. Admission uses the actual measured patch. |

Checkpoint format and experiment revision are different identifiers. The
baseline uses v9. The local `revision9/package.py` and `revision11/package.py`
in `outputs/evidence/a1-full-act-20261209/` enabled v8 pressure recovery and
v9 withdrawal feedback on the v6 lineage. The separate v7 live-feedback
experiment is readable. Its trainer is archived in Git at `2e04549`.
Rebuilding the frozen checkpoint from a source checkout alone is unsupported.

## Run and score

Use `ISAAC_PHYSICS_PROFILE=newton_steel_native scripts/isaac-run.sh scripts/pilot_physics.py rollout --help`
for required case and asset inputs. Select `--family act --temporal-act --full-a1-act --checkpoint CHECKPOINT` with the matching protocol,
setup and recipe. Supply an independent reference only when one exists. Start from ordinary inspection without a specialist,
teacher, reference prefix or saved state. The posture decoder supplies 12
increments per chunk. The runner adapts each row at 60 Hz using the actuator
receipt. The external motion, load and stop checks run on every dispatch.
Synchronous simulation does not establish a robot deadline.

`scripts/score_full_a1.py ROOT OUTPUT` checks the original matched seed-6200
recordings. Use the paired workflow below for revision 13.
The [prospective temporal panel](b1-policy-pilot.md#prospective-temporal-evaluation)
uses a separate protocol for development selection and sealed evaluation.

## Compare a candidate with revision 13

Use the [frozen archive](../experiments/a1-full-act.md#frozen-a1-simulation-baseline-and-demonstration)
and the [native Steel installation](purdue-b1-robot-and-contact.md#install-the-native-b1-runtime).
Verify the archive digest, extract to a fresh directory and run
`sha256sum --quiet -c files.sha256` from inside it. Follow its README to
link the external perception weights and verify the robot and weights against
`freeze.json`. Keep the snapshot intact. Run from the current checkout with
the GPU available. Set `BASE` to the extracted directory, `MODEL` to the
candidate checkpoint and `OUT` to a new directory outside the snapshot.

```bash
export ISAAC_PHYSICS_PROFILE=newton_steel_native
scripts/isaac-run.sh scripts/compare_full_a1.py record "$BASE" "$MODEL" \
  D1-6211-shoulder-minus1deg --output "$OUT"
```

The command runs one ordinary start using the current checkout, the frozen
case and calibration, and the supplied ACT. It writes the resolved recipes,
a case directory and `comparison.json`. Choose case names from
`results/final-review/paired-results.json` inside the snapshot. Match the
original GPU host where possible and disclose differences. A change in
controller, checkpoint, perception or scoring requires its own revision.

For a panel, supply each candidate recording directory once. Use one
checkpoint and one controller revision per comparison.

```bash
scripts/isaac-run.sh scripts/compare_full_a1.py compare "$BASE" "$MODEL" \
  "$RUN_A" "$RUN_B" --output comparison.json
```

The [comparison tool](../../../scripts/compare_full_a1.py) checks the reset,
arm commands, applied targets and independent contact trace, replays each
learned request on CUDA and recomputes the physical finish, sensor verdict
and both stop windows. The raw pilot exit code alone cannot score this panel
because the matched loaded-hold reference is unavailable. A successful
comparison command means the evidence was processed. Read `physical` and
`recognized` for the actual trial outcomes.

Totals use only the supplied pairs. `missing` identifies untested cases,
and `changes` lists gains and losses separately. An incomplete panel remains
partial. Invalid or duplicate cases stop the comparison. The archived
recordings predate per-run inference seed and tick-budget reporting, so
`budget_verified` is false for those recordings. New reports must match
the declared budget and inference seed. A short diagnostic cannot substitute
for a panel trial.
