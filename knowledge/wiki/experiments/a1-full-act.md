# Experiment 2 — One ACT from inspection to a clear hand

Can one policy open both training doors, withdraw and settle from an ordinary
closed start? Compare with the original December 6 controller in
[[a1-contact-plateau]] at centered placement, 90% light and seed 6200. The
development pilot and the loaded-hold benchmark have separate denominators.

## Supervision

The December 9 audit starts at code revision `248228f`. Run
`scripts/prepare_full_a1.py` on the original sensor attempts on each host and
with `--historical` on the workstation. The historical membership is the
October 23 qualified base and the new qualified D1/D2 cells in the October 26
matrix. The earlier nominal and gentle additions were superseded by the
operational review in `base-qualified-source-audit.json`. Intersect historical
prepared eligibility with current teacher eligibility. For December sources
use [[../topics/b1-policy-pilot|sensor demonstration admission]] on the raw
recording and evaluator trace. A successful takeover contributes its expert
suffix only. Otherwise union separately verified acquisition and sustained
push masks on that recording. Learner commands can supply acknowledged
history only. A failed subsequent push cannot qualify withdrawal.

`scripts/index_full_a1.py` merges mirrors, verifies historical cluster windows
and assigns whole recordings before windowing. A renamed copy with identical
measurements and commands counts once. The split reserves five training-door
recordings, including a complete cycle per door. No development or sealed
test identity contributes. Of 245 unique admitted recordings, 240 supply
456,148 training commands and 453,673 windows. The other five supply 16,789
validation windows. All previously indexed starts from 62 Gautschi source
names remain represented. Inspection and injected errors have no target
weight. Twelve-row windows can span real transitions. Only the recording end
permits padding.

| Training stage | D1 eligible | D1 masked in admitted sources | D2 eligible | D2 masked in admitted sources |
|---|---:|---:|---:|---:|
| Approach | 25,823 | 620 | 63,611 | 489 |
| Acquisition | 8,801 | 60 | 21,615 | 59 |
| Push | 62,928 | 3,077 | 242,215 | 4,885 |
| Hold | 4,020 | 1,124 | 4,512 | 2,275 |
| Withdrawal | 6,002 | 6,958 | 9,702 | 6,905 |
| Settle | 2,040 | 2,280 | 4,879 | 13,350 |

D1 training has ten earlier complete cycles, 26 earlier partial recordings
and 48 recent partial recordings. D2 has 12 earlier and 13 recent complete
cycles, 25 earlier partial recordings, six successful teacher suffixes and
100 recent partial recordings. The D1/D2 counts of windows spanning
acquisition into push are 495/1,374. Withdrawal into settling has 187/418.
D1 lacks a complete recent sensor-teacher withdrawal. The older trajectories
supply coverage under different dynamics and timing. Their transfer remains
an empirical question. See `outputs/generated/a1-full-act-20261209/dataset/manifest.json`
for scopes, exclusions, unstaged prefixes and split membership.

Each label is the seven applied arm targets minus the same tick's measured
positions, independently checked against the named joints in the full robot
stream. Subtracting the preceding acknowledged target's deflection gives
a target increment for training. Adding that deflection back at execution
recovers A1. Requested targets, future measurements, phase, door identity,
simulation truth and scoring signals are absent from the feature vector.

There are 39 rejected D1 and 33 rejected D2 episode names with stage records
after removing mirrors. They exclude another 3,922/6,938 approach, 625/2,202
acquisition and 122/516 push rows, zero later staged targets, 62,928/49,896
inspection and 29,832/16,156 unstaged commands. One additional D1 recording
has no stage column. In the admitted training set 29,559/18,107 unstaged
commands and 87,816/198,216 inspection rows also have zero supervision.
Validation reserves 961/943 approach, 338/346 acquisition, 3,210/9,465 push,
180/180 hold, 360/519 withdrawal and 120/189 settle targets.

## Fit and checkpoint selection

Run `scripts/train_full_a1.py --data dataset --output run` on CUDA. The input
has 109 values. These are current arm positions, velocities, acknowledged
target deflections, position changes over 6, 30, 120 and 240 ticks and a
6 × 10 pooled depth view at the last inspection waypoint. Only the arm and
acknowledgement features change during manipulation. The network has no
live image, contact or force input. A single CVAE ACT predicts 12 increments.
Half the sampling mass follows natural window frequency within each door,
40% balances stages and 10% emphasizes crossings. Both doors have equal
mass. Statistics use training starts only. Select by mean absolute error
across door and starting-stage groups, with the inference latent fixed to zero.

At batch 512 Gilbreth job 13008758 measured 97 updates/s on one A100.
Gautschi 20334284 measured 121 on one H100 and 102 on two. The second GPU
slowed this small model. Gilbreth 13008802 ran the single training fit on
one available A100 in 121.4 training seconds. Update 12,000 won selection
at 0.0433 mrad mean chunk error and 0.0310 mrad first-row error. These are
offline increment errors. They do not measure cumulative trajectory drift.
The checkpoint is `outputs/generated/a1-full-act-20261209/run-13008802-1/best.pt`.

## Execution boundary

Use `scripts/pilot_physics.py rollout --family act --temporal-act --full-a1-act`
with the single checkpoint and the original lighting, setup, operational and
door-specific evaluator reference files. The common neck inspection holds
the arm parked. From 25.2 s the same network predicts at 60 Hz, executing
only the first row and replanning on the next observation. No specialist,
demonstrator, reference prefix, posture shaper, wrist servo or release
trajectory runs. The previous target comes from the actuator receipt.
Across two original recordings the deployed history and reconstructed
first-row A1 labels matched all 1,522 D1 and 3,498 D2 eligible window starts.

The existing geometry, load estimation, observed contact, bounded motion
admission, target and speed limits, and stop checks stay external. The
sensor monitor marks the original 1.51 s coast forecast for a 42° goal.
Its timestamp occupies the legacy `release_switch_time_s` score field.
It never changes the ACT command or selects a network. Completion requires
observed opening within the 0.5° tie, measured retreat, both fingers clear
by at least 10 mm for two seconds and a settled tail. Independent physics
scoring and two continuing stop windows run outside the actor. This is
synchronous simulation with 240 Hz physics. Wall-clock deployment is untested.
