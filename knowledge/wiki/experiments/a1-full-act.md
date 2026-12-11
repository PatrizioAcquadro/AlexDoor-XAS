# Experiment 2 — One ACT from inspection to a clear hand

Can one policy open both training doors, withdraw and settle from an ordinary
closed start? Compare with the original December 6 controller in
[[a1-contact-plateau]] at centered placement, 90% light and seed 6200. The
development pilot and the loaded-hold benchmark have separate denominators.

**Result.** Revision 12 completed both ordinary-start Steel trials with the
same ACT checkpoint. D1 ended 42.02° open with 51.70 mm hand clearance,
and D2 ended 42.71° open with 45.31 mm clearance. Both settled, recognized
completion from sensors and passed both stop checks. See [[#Revision 12 matched result]].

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

The original fit used `scripts/train_full_a1.py` at `11994b1` on CUDA. The input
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

## Matched Steel results, December 9

The single ACT completed **0/2**. The frozen December 6 controller completed
**2/2** in the two original centered successes. This is a deliberate comparison
on known baseline successes on training doors. It estimates neither generalization
nor success probability. D1 ran on an Elab4 3090, with its original baseline
on Blackwell. Both D2 recordings came from Elab1's 4090. Runtime setup,
robot asset, seed, lighting, motion limits, physics and per-door scoring
references matched. An earlier D1 worker launch had a missing interpreter
before action and supplied no policy outcome. The retry used Elab4's existing
sensor runtime. The frozen bundle and separate development pilot were untouched.

| Controller | Door | Learned commands | Sustained under contact | Final opening | Final gap | Retained open and clear | Sensor finish |
|---|---|---:|---:|---:|---:|---:|---|
| Frozen | D1 | 2,637 | 39.23° | 41.95° | 51.14 mm | 2.08 s | Yes |
| Single ACT | D1 | 502 | 0° | 0° | 104.72 mm | 0 s | No |
| Frozen | D2 | 3,072 | 40.20° | 42.20° | 48.31 mm | 2.63 s | Yes |
| Single ACT | D2 | 505 | 0° | 0° | 13.62 mm | 0 s | No |

All four had zero teacher commands, no physical violations, and passed the
two- and four-second stop checks. Neither ACT approach made physical contact.
Its terminal gap measures distance still to travel. Both controllers scored
0/2 on the separate loaded-hold benchmark. The frozen policy coasted to
the goal after release. Its sustained loaded angles were below the D1/D2
80% reference thresholds of 40.05°/40.70°.

### First divergence and stop causes

Both pairs had identical observed arm positions at 25.2 s. The very first
applied command differed. D1 shoulder X moved +0.216 mrad versus −7.500 mrad.
D2 gripper Y moved −0.236 mrad versus +7.500 mrad. After one second the
tools differed by 14.6 mm on D1 and 6.7 mm on D2. At the respective stops
the differences were 136.9 mm and 26.0 mm. CUDA replay from the logged
sensors and acknowledgements reproduced all 1,007 dispatched requests
exactly. Applied targets minus measured positions agreed with those requests
within 0.00012 mrad. No simulated replan was skipped, although every full
wall-clock interval exceeded 16.7 ms.

- **D1.** At 33.567 s the next proposed motion and stop reached a forecast
  gripper Y upper bound 0.119 mrad past the main calibration. The extension
  covers 1 N and the motion check required 10 N. The conservative swept
  volume could not establish contact-free motion and stopping. The monitor
  declined command 503 while measured contact was absent.
- **D2.** At 33.613 s the measured gripper Y position fell 0.089 mrad below
  the lower load calibration. The observer stopped after command 505. The
  joint was inside its mechanical limits and native contact force was zero.

These are support and confidence refusals. Neither establishes a dangerous
load or shows that extending the calibration would produce a finish. The
large differences in approach developed before either boundary. Pushing,
withdrawal and settling remain untested in closed loop for this checkpoint.

The 109 starting features matched 27 recent D1 and 91 recent D2 training
starts within 1e−6 per coordinate. Every matched teacher target moved
gripper Y by +7.5 mrad. The network chose −0.103 and −0.236 mrad.
The 23 older D1 and 24 older D2 approach starts all moved that joint in
the negative direction from different measured inputs. This identifies
an error on supported starts. The relative contributions of mixed teacher
styles, sparse start sampling and the loss remain unresolved. Revision 2
addresses these together, so it cannot isolate the benefit of each change.

### Evidence

The local evidence directory `outputs/evidence/a1-full-act-20261209/`
contains the selected weights, training logs, source manifest, four offline
scores, aligned trajectories and replay checks. The scores record each raw
directory. The D1 baseline is on Blackwell and the single ACT D1 run on
Elab4. Use `PYTHONPATH=src python scripts/score_full_a1.py RUN OUTPUT_STEM`
on the recording host. It replays physical scoring, compares command clocks,
checks the observed terminal window with encoder forward kinematics and
recomputes both stops from the saved arrays. The matching comparison uses
the original December 6 panel. Implementation revisions are `d4c1ac6`
for intake, `11994b1` for training and `d1c39b2` for execution.

## Revision 2 — Learning the approach from an ordinary start

The first ACT drew recent genuine first commands only 0.023% of the time.
The mean absolute first-command error was about 5.9 mrad per joint on the
recent held-out D1 and D2 approaches. Both missed the initial wrist motion.
The deployed network uses the first of twelve predictions and integrates
its increments into acknowledged targets. The original loss gave every row
the same weight. Even on recorded teacher inputs, signed first-row errors
accumulated during approach. A good mean over thousands of steady push rows
can coexist with a missed start and substantial closed-loop drift.

The 27 recent ordinary D1 training starts had identical original inputs but
different camera-selected contact points. Their joint positions spread by
up to 0.46 rad at six seconds. A pooled inspection image cannot resolve that
choice. The live actor now uses the observed patch offset at the first
decision and current decision, the observed normal and its difference from
the measured tool axis. Encoder path length summarizes motion since reset.
These 14 additional values include geometry availability. The actor never
receives a stage, episode index, door identifier or command schedule.
Revision 1 checkpoints retain the original input path.

Use `scripts/extract_full_a1_geometry.py` on the recording hosts and
`scripts/context_full_a1.py` on the merged numerical dataset. Only measured
patch and tool geometry at the decision clock enters the new context.
Missing geometry stays masked on older sources. Of 245 reviewed recordings,
34 carry these measurements, including eight D1 and two D2 ordinary approaches.
Two additional whole recordings, one per door with geometry, are held out
alongside the original five. The 238 training recordings supply 450,756
eligible targets, 448,292 windows and 151 genuine first commands. Seven
validation recordings supply 22,170 windows. Only one ordinary D2 training
cycle has the full geometry stream. D1 still lacks a recent complete cycle.

| Revision 2 training stage | D1 eligible | D1 masked | D2 eligible | D2 masked |
|---|---:|---:|---:|---:|
| Approach | 25,126 | 620 | 63,035 | 489 |
| Acquisition | 8,642 | 60 | 21,450 | 59 |
| Push | 61,830 | 3,046 | 239,746 | 4,885 |
| Hold | 4,020 | 1,124 | 4,512 | 2,275 |
| Withdrawal | 6,002 | 6,958 | 9,543 | 6,905 |
| Settle | 2,040 | 2,280 | 4,810 | 13,350 |

These are counts inside admitted training recordings. D1 contributes 83
recordings with 36 genuine starts and D2 contributes 155 with 115 starts.
There are 484/1,363 D1/D2 windows crossing acquisition into push and
187/407 crossing withdrawal into settling. Windows from one recording
share observations and do not represent independent attempts.

Run the revised trainer with `--context context.npz` alongside the original
`--data` and a fresh `--output`. Per door, the sampling mixture assigns
3% to starts following uninterrupted inspection, 7% to the next eleven
rows, 25% to complete cycles, 22% to ordinary episodes with geometry, 8%
to corrections and other partial supervision without genuine starts,
15% to equal stage coverage, 10% to transitions and 10% to all rows.
The episode groups weight sources equally within each group. Accounting for
overlap, the sampling share of genuine first commands rose from 0.028% to
3.02% and complete cycles rose from 42.6% to 51.0%. The training budget
doubled, so sources without an ordinary start also received more expected
draws despite their smaller share (21.9% to 17.3%). Existing correction masks
remain in force. The failed learned rollouts contribute no targets.

The revised loss adds first-row and net chunk displacement errors to the
original masked ACT objective. Checkpoint selection includes held-out start
error amortized over a chunk and mean signed approach bias per joint in
addition to stage-balanced error. These diagnostics guide selection. Only
closed-loop task outcomes determine whether the controller works.

### Revision 2 training and checks

Implementation `45ea3b5` trained from scratch in Gilbreth job 13009441 on
one A100. The previous throughput comparison supported retaining one GPU
and batch 512. The 24,000 updates took 261 s of training and 286 s of
allocation (0.079 GPU-hours). Validation selected update 23,000. Deployed
features agreed with the training inputs at 10,401 eligible decisions across
four geometry recordings, two held out. On the same two recent held-out
starts used for the original diagnosis the initial errors fell from about
5.9 mrad to below 0.01 mrad per joint. The new checkpoint produced the
teacher's positive wrist movement. This resolves the initial sign error
in replay. It does not establish contact or complete-task success.

The local directory `outputs/evidence/a1-full-act-20261209/revision2/`
preserves the effective train and validation split, selected weights,
training log, observed context, offline checks and matched comparison.

### Revision 2 results under the unchanged execution limits

The first-command fix carried into Steel on both doors. Both initial wrist
commands moved in the intended direction. The matched pair still scored
**0/2**. Neither hand reached the door. There was no physical violation,
no teacher action and no sensor finish. All four stop windows passed.
The D1 launcher initially resolved the frozen setup outside its directory.
The retry passed the original corpus check with a local copy of the same
setup. That startup failure had no action and is separate from the trial.

| Door | Commands | Gap at 6 s, first ACT | Gap at 6 s, revised ACT | Gap at 6 s, frozen success | Revised final gap |
|---|---:|---:|---:|---:|---:|
| D1 | 480 | 132.9 mm | 26.2 mm | 25.9 mm | 27.7 mm |
| D2 | 578 | 26.5 mm | 51.8 mm | 48.1 mm | 31.2 mm |

Six seconds is measured from the first arm command. The hand still needs
to align and establish contact. Being closer at this instant does not imply
a better task outcome. Both revised trials stopped because predicted joint
positions through the next motion and stop exceeded the calibrated load
range. D1 reached this condition on gripper Y and D2 on shoulder Z.
The actual joints remained within their mechanical limits. CUDA replay
reproduced all 1,058 requests from the sensor and acknowledgement histories.

On D1 the forecast barely crossed the boundary while the physical finger
gap closely matched the successful approach. A conservative bound on
relative motion over the two-second stop prevented the runtime from
certifying contact-free motion. The observed stopped trajectory alone
cannot establish what would have happened under the rejected command.
On D2 the shoulder continued to advance past the range visited by the
successful approach. Comparing 576 ticks with a recent centered D2 teacher,
the accumulated shoulder increment difference was 3.3 mrad on the teacher's
history and 21.3 mrad on the actor's history. Averaging six or twelve
overlapping increment predictions increased the latter difference in
fixed-trace replay. These comparisons diagnose sensitivity to feedback.
Neither the exact contact point nor an exact joint trajectory is a task
acceptance condition.

### Calibrated setpoint comparison

The optional `--limit-a1-setpoints` flag in `890c9cb` bounds all seven joint
targets before motion admission on every tick. It uses the
existing loaded position bounds, including only extensions qualified at
the stopping force, and reserves one control interval at the configured
joint speed. The loaded bounds already include acceleration and stopping
travel. For a reset outside this planning range the previous acknowledged
target can be held or moved inward. The limit never forces a return step.
It cannot supply a task trajectory, choose a contact or trigger withdrawal.
The network, learned observations, physical limits, calibration and all
independent refusal and completion checks stay unchanged. The rollout report
stores the range and the number of limited predictions.

On D2 the limit affected 279 of 826 dispatched commands. The hand made
continuous valid contact for the final 0.60 s. The door began to move but
the wrist X forecast left the calibrated load range. The measured wrist
deflection from its acknowledged target grew to about 0.5° under contact.
The joint remained inside its mechanical limits. Limiting a target alone
cannot bound measured deflection under load. The hand was still loaded at
the last command and there was no withdrawal or completion signal.

| Door | Sustained under contact | Final opening | Final gap | Retained open and clear | Sensor finish | Two- and four-second stops |
|---|---:|---:|---:|---:|---|---|
| D1 | 0° | 0° | 7.52 mm | 0 s | No | Both passed |
| D2 | 0.02° | 0.78° | 0.26 mm | 0 s | No | Both passed |

On D1 the limit changed 3,392 of 4,076 commands. At the time the frozen
controller first made contact the hand was still 46 mm away. Shoulder X
spent 3,206 requests at a bound. Even the successful D1 run used targets
outside the optional range on that joint for 797 ticks. The sensor monitor
started its search after nearly 62 s of arm motion and exhausted its 6 s
time budget after 15.8 mm of search travel. Peak native contact force
remained zero. The task failure was the lack of contact throughout the run.

The extra pair scored **0/2** with zero teacher commands and no recorded
physical violations. CUDA replay reproduced all 4,902 requests. Both
also failed the separate loaded-hold benchmark. Increasing search time
would leave the long detour and the under-load deflection unresolved.

## Revision 3 — Learning recovery from complete autonomous cycles

The qualified demonstration fit in revision 2 remains the parent. A
separate distillation pass uses complete autonomous successes on the two
training doors. This adds recent D1 examples from acquisition through
withdrawal. These are policy outputs, kept separate from expert labels.
The two original matched scoring recordings are excluded. Other runs on
the same conditions and seed are present, so these trials measure task
execution on familiar conditions.

`scripts/prepare_full_a1_distillation.py` checks ordinary starts, a continuous
learned command stream after inspection, physical and sensor completion,
both stops and no reference commands or physical violations. Mixed-control
prefixes, unsuccessful trials and teacher handoffs are excluded. Only
measured geometry, inspection depth, encoder histories and acknowledged
joint targets are exported as observations or labels. No score, stage or
door identifier is an actor input.

`scripts/distill_full_a1.py` assigns whole recordings before chunking.
D1 has 16 training runs with 42,461 commands and two validation runs with
5,196. D2 has 27 with 90,063 and two with 6,420. The sampler balances doors
and recordings. A single ACT learns 12 increments, replanning every tick.
Sine and cosine features encode the seven acknowledged joint angles at
three scales. During training, joint offsets perturb the current position
and receipt together. The target corrections spread the return over a
chunk. This is a local approximation that preserves the logged tracking
deflection and camera measurements. It does not simulate new contact.

Selection measures accumulated command drift over 48 ticks on held-out
sensor histories. The physical test uses the original motion admission,
load checks, stop and completion criteria. The optional revision 2 limit
is disabled. No donor network, trajectory, stage switch or recovery rule
runs alongside the deployed network.

### Training and verification

Implementation `465587e` ran on one A100 in Gilbreth job 13013618. The
32,000 updates took 351 s of training and 372 s of allocation (0.103
GPU-hours). Validation selected update 4,000. In an additional 96-tick
feedback check, average absolute accumulated joint drift fell from 9.29
to 2.50 mrad. CUDA replay checked runtime feature construction across all
11,616 held-out commands. This diagnostic holds the remaining sensor
inputs fixed and cannot establish task success.

The matched Steel pair uses a copy of the experiment runtime at `03318c5`
with the revised ACT, isolated from the concurrent development changes.
Two Blackwell launches ended before any arm commands, first on a missing
renderer path and then on a stale Point2Pose interpreter link. Both doors
started learned control with the existing native renderer and sensor runtime.
The two Steel processes share the GPU and use separate caches and recordings.
The checkpoint, autonomous source split, logs and launchers are in
`outputs/evidence/a1-full-act-20261209/revision3/`.

### Closed-loop result

The third fit completed **0/2**. Both doors stayed closed without contact,
teacher commands or recorded physical violations. Both the 2 s and 4 s
stops passed. Neither sensor completion nor the separate loaded hold passed.
CUDA replay reproduced all 1,032 requests exactly.

D1 closed only 23 mm of the initial 162 mm gap in 463 commands. Its
shoulder then exceeded the load model's calibrated position range by
0.12 mrad. That small excursion was not a mechanical failure. The approach
had already fallen behind by about 29 mm at 2 s. D2 closed most of its gap
in six seconds but turned out of alignment before contact. The monitor
stopped it 22 mm short after 569 commands. In both cases the first command
differed slightly from the comparator. The accumulating motion error
prevented the task. Short replay had preserved the recorded velocities,
tracking deflections and camera histories as the predictions diverged.

## Revision 4 — Single ACT with local posture features

Use the same 43 training runs and four reserved recordings. The query
contains the last seven acknowledged targets, the initial camera-selected
patch offset and the latest measured panel normal. Cluster unordered
training observations only. The 24 nearest centroids supply a weighted
learned embedding and a local joint origin for the ACT decoder. Keys have
no actions, ordering, source identity or phase. The learned residual and
the displacement to that origin together predict twelve target increments.
During fitting, perturb the receipt and distribute the return over the
chunk. One decoder runs throughout.

A preliminary checkpoint stalled from all four held-out starts when
discarding eleven increments after every prediction. The initial maneuver
reverses several joints over a short distance. Executing the full chunk
carried the arm to the observed static plane from all four starts, also
with the measured lateral offset perturbed by ±5 mm. This checks commanded
kinematics only. A separate full-duration check supplies the recorded
camera normal at each decision. It cannot measure contact or opening.

The network now replans every 12 ticks (0.2 s). The runner still queries
the A1 adapter every tick. Its query timing measures dispatch, including
cached rows. The adapter adds the latest acknowledged target minus current
measured position to each predicted increment. Each command passes through
the original admission, slew, load and stop checks. The common inspection,
perception, sensor-only finish monitor and subsequent stop checks stay
outside the network. No switch, reference command or scripted withdrawal
is enabled. Earlier checkpoints retain single-row execution.

Implementation `187a07f` trained for 24,000 updates on one Gilbreth A100
(job 13015291, 571 s allocated). Update 9,000 achieved the lowest
120-tick drift in the single-row validation diagnostic. With full chunks
it reached the observed plane from all 12 original or perturbed starts.
With logged camera normals, commanded retreat reached about 41 mm on all
four reserved sequences. The deployment checkpoint matches the final
selection byte for byte. Training records and the independent checks are in
`outputs/evidence/a1-full-act-20261209/revision4/`.

### Matched Steel result

Both doors made contact. The same ACT completed **0/2** open-and-clear
trials and **0/2** loaded holds. Both sensor finishes were false. Both
stops passed on each door, with zero teacher commands or physical
violations. CUDA replay reproduced all 1,947 requests. The first dispatch
differed by less than 0.02 mrad from the comparator on either door.
The first consequential divergence was a loss of pressure during opening.

| Door | Valid contact ticks | Sustained | Final | Peak force | Final clearance |
|---|---:|---:|---:|---:|---:|
| D1 | 247 | 3.98° | 4.82° | 2.77 N | 0.17 mm |
| D2 | 91 | 0.97° | 1.73° | 4.65 N | 0.32 mm |

Near the end, D1's target advanced at about 8–9 mm/s along the tool
axis while the hand moved at 10–11 mm/s. D2 showed about 5.9 versus
7 mm/s. Pressure decreased on both. D1 lost all native force for three
ticks before a weak final sample. D2 ended with five unloaded ticks.
Both stopped on uncertain or lost load before withdrawal. The small
gaps alone do not diagnose this failure.

## Revision 5 — Continuous load feedback

The displacement-only ACT cannot tell whether its last target kept
pressure on the moving panel. Fit one additional scalar per posture token
to the normal load estimated from measured robot feedback. Each label is
from the same clock as its observation. The 47 original sensor logs match
the donor recordings sample for sample. Equal recording weights cover the
43 training runs only. No contact status, evaluator force, release event
or task stage is an actor input. No new action network is trained.

The same attention weights that supply the ACT's local posture features
now predict the load to maintain over the next chunk. Outside the decoder,
a continuous feedback term adjusts the seven target increments along the
observed panel normal. The tool Jacobian projects measured joint velocity
onto the normal. The adapter follows this speed as supported load builds,
adding a correction for the difference between predicted and measured
pressure. Both predicted demand and the measured lower force bound must
support the adjustment. The training loads span about 2 N. The correction
is capped at 6 mm/s, the common 3 mm compression allowance divided by the
0.5 s sustain interval. Motion admission, physical limits, sensor finish
and stop checks are unchanged. The motion of the contacted hand is an
estimate of the moving panel's speed, which may differ during slip.

Gilbreth A100 job 13015660 completed the fit. The deployed RTX 4090 repeat
used identical ACT weights and agreed within 0.000001 N across all 12,089
pressure values. Replaying the failed histories increased forward motion
during falling support on both doors. This diagnostic cannot establish
that contact will persist. See `outputs/evidence/a1-full-act-20261209/revision5/`.

### Matched Steel result

Revision 5 (`d3a19d9`) completed **0/2** open-and-clear trials. It made
substantial opening progress on both doors. Initial joints matched the
frozen successes. First commands differed by less than 0.02 mrad. The
physical and sensor finish both failed, both stops passed on each door,
and neither run issued a teacher command or recorded a physical violation.
The separate loaded-hold score was **0/2**. CUDA replay reproduced all
4,499 requests.

| Door | Sustained | Final | Final hand gap | First consequential divergence |
|---|---:|---:|---:|---|
| D1 | 11.01° | 11.82° | 0.09 mm | Contact was acquired about 43 mm laterally from the frozen comparator's contact. At 11.82° the observed workspace could no longer certify the positive finger's swept and stopping volume. The load estimate was still 0.30 N. |
| D2 | 41.10° | 41.49° | 0.79 mm | The observed opening monitor reached its coasting anchor. The ACT began backing off its spring-loaded target, but contact was lost before both fingers had a certified outward request from the measured pose. |

On D1, the refusal was a lack of clearance evidence. There was no
recorded collision. On D2, the first retreat chunk predicted 3.45 mm
of outward target travel with 1.19 mm of stored normal deflection.
The hand did not clear the panel or settle. The remaining fraction of
a degree is not the explanation for the failed task.

## Revision 6 — Repeatable initial contact and unloading the actuators

Use the same ACT weights and pressure values. Fit a prior over the first
observed camera patch from each of the 43 complete training donors. The
kernel width (24 mm) is estimated from patch dispersion within repeats
with identical pooled inspection depth. A local spatial median reduces
sensitivity to selecting different points on the same panel. The live
measurement retains weight and dominates far from the training examples.
Only the ACT's initial observation embedding changes. The current camera
normal, selected material, motion admission and collision monitor continue
to use the actual observed patch. No door identity or second motor policy
is introduced.

When the ACT predicts outward motion against stored normal deflection,
use the remainder of its own chunk to estimate how much of that deflection
it plans to unload. Rebase that fraction of the joint target on measured
encoders and reduce the pressure trim by the same fraction. This actuator
compensation is external to the network. It cannot start a retreat from
an inward increment. Every revised row still passes the same slew, load,
geometry and stop checks.

On CUDA, four held-out starts and their ±5 mm lateral perturbations all
reached the stationary observed plane. On the previously failed D2 history,
the first retreat row moved every finger-cover vertex outward from the
measured hand and from the previous target. These checks do not establish
physical clearance or task success. See `outputs/evidence/a1-full-act-20261209/revision6/`.

### Matched Steel result

Revision 6 (`62d7df8`) completed **0/2** open-and-clear trials. The
frozen comparator completed both under the same start, light and seed.
Independent CUDA replay reproduced all 4,567 learned requests. Both
stop windows passed on both doors. Neither run had a teacher command
or a recorded physical violation. The separate loaded-hold score was 0/2.

| Door | Sustained | Final | Final hand gap | What ended the trial |
|---|---:|---:|---:|---|
| D1 | 6.88° | 7.66° | 0.13 mm | Contact was acquired within 15.4 mm laterally of the frozen success. Under supported load the measured axis error was 0.62°, and the camera uncertainty was 5.05°. The orientation check could no longer certify the 5° limit. |
| D2 | 41.06° | 42.26° | 27.65 mm | The hand withdrew. The native tracker lost the selected material at 80.40 s, with zero measured registration pairs. Only 0.68 of the required 2 s had accrued in the physical open-and-clear window and the sensor finish was false. |

Both failures occurred after contact acquisition. D1 gives no evidence of a
physical collision or a grossly misaligned wrist. D2 gives evidence of
physical withdrawal, with settling and sensor completion unconfirmed.

## Revision 7 — Train the motor on observed contact feedback

The revision 6 ACT chose motion from acknowledged joint targets, an initial
camera patch and the current panel normal. Load feedback and actuator
unloading were applied outside its decoder. Its motor could not distinguish
two observations with the same query but different wrist lag or contact force.

Fine-tune that ACT using current encoder speeds, the difference between the
last applied target and measured angles, the current patch offset, the
wrist-to-normal axis difference and the preceding interval's load estimate.
Normalize these channels on training rows alone. The initial inspection has
no preceding contact command and uses zero initial load. The ACT predicts
12 target increments and refreshes its plan after three dispatches (50 ms).
The action at every tick is the last acknowledged target plus its predicted
increment minus the current measured seven-joint position. This version has
no external pressure trim or unloading command. Inspection, observation
processing, target and slew limits, physical admission, completion sensing
and both stop checks remain outside the network.

The warm start retains supervised pretraining and the earlier fine-tuning
on autonomous successes. The new motor fit uses the same 43 complete
training recordings. Four other entire recordings remain reserved.
Each door and recording keeps its previous total sampling weight.
Within each recording, 70% is uniform over the whole episode, 3% is
reserved for the genuine first command, 7% for the first chunk, and
10% each for the windows around sustained load onset and release.
Measured load determines the sampling windows offline. No phase,
door identifier, outcome or future load is an actor input. Neither
matched comparator nor failed Steel trial provides a motor target.

Gilbreth A100 job 13021402 ran 10,000 updates in a 235 s allocation
(0.065 GPU-hours). The final checkpoint ranked highest on the held
feedback replay. Its deployment path agreed with the training feature
path across all 11,616 decisions in the four held recordings. These are
recorded-sensor checks. The matched Steel trials use the same checkpoint
for both doors.

### Matched Steel result

Revision 7 (`de685c2`) finished **0/2**, compared with **2/2** for the
frozen baseline. Both starts matched the reference joints, lighting, reset
seed and physical setup. The first applied commands agreed within 0.005 mrad.
CUDA replay reproduced all 2,019 requests. Both stop windows passed on both
doors. Teacher commands and recorded physical violations were zero. Neither
sensor finish fired. The separate loaded-hold result was 0/2.

| Door | Sustained | Final | Final hand gap | First consequential divergence |
|---|---:|---:|---:|---|
| D1 | 6.55° | 7.28° | 0.22 mm | All 24 native samples in the final 100 ms carried fingertip load. The camera and encoder estimate placed the wrist 0.79° from the panel normal. The 4.21° geometry allowance exhausted the 5° alignment budget. The frozen success was at 7.15° at the same elapsed time. |
| D2 | 0.72° | 1.46° | 0.23 mm | Contact began at 37.40 s in both runs. In the final 100 ms the new ACT retained load in 3/24 native samples, with zero force in the last eight. The frozen success retained contact at the same time. |

D2's early contact loss recurred when the motor relied on its newly learned
response to measured load. Revision 6, which included continuous pressure
feedback, retained contact to 41.06° and withdrew. The two versions also
differ in motor weights and replanning interval, so this comparison cannot
isolate the effect of pressure compensation alone.

## Revision 8 — Reobserve the panel during push and withdrawal

Use the full-task revision 6 ACT and its existing pressure compensation on
both doors. This is a sensor-processing comparison using that exact motor
checkpoint. D1 previously stopped when the visible patch could no longer
certify the wrist orientation. D2 withdrew, then lost all native material
correspondences before completing the settling window.

Both runs use the same six-batch camera recipe. The tracker can retain 180
reference points and retry registration from its previous supported pose
using current measured correspondences. It can remeasure the originally
selected patch on its current depth component. An earlier four-trial study
tested these settings with a different controller. Physical setup, 90% light,
seed 6200, safety limits and scoring follow the frozen comparison. The actor
receives the resulting causal measurements and its acknowledged commands.
The camera pipeline runs outside the ACT. See [[a1-contact-plateau#Camera recovery and wrist lag on D1]].

### Matched Steel result

Revision 8 completed **1/2** ordinary open-and-clear trials at the centered
90%-light start on seed 6200. The same ACT controlled each full attempt.
Both initial arm postures matched the frozen comparator, which completed
2/2. CUDA replay reproduced all 5,254 requests. Both doors passed the
2 s and 4 s stop checks, with zero teacher commands and zero recorded
physical violations. The separate loaded-hold benchmark scored 0/2.

| Door | Sustained opening | Final opening | Final hand gap | Open-and-clear result |
|---|---:|---:|---:|---|
| D1 | 22.56° | 23.23° | 0.35 mm | Contact began at 39.70 s. During the push the load fell to zero. Only 7/24 native samples carried force in the final 100 ms. At the same elapsed time the frozen success was still in contact at 24.71°. |
| D2 | 41.11° | 42.68° | 45.18 mm | The physical opening and clearance persisted together for 2.87 s. Independent sensor replay confirmed 2.00 s clear and 36.24 mm retreat from the observed anchor. |

On D1 the ACT still requested forward motion. At command index 1807 its
learned increment projected 0.237 mm along the measured panel normal,
the wrist encoder speed corresponded to 0.132 mm per tick, and the
delivered target advanced 0.144 mm. The ACT expected 0.325 N while the
latest sensor interval measured 0.085 N. The pressure loop continued
to slow the request as support fell. The coasting finish had yet to
start. See `outputs/evidence/a1-full-act-20261209/revision8/`.

## Revision 9 — Preserve the ACT's forward request when contact is fading

Keep the revision 8 motor weights, learned pressure demands, camera settings
and execution limits. The external pressure controller uses the latest three
completed sensor intervals and the calibrated 100 ms support window. When two
successive declines place measured load below both the ACT's demand and the
window's lower force estimate, extrapolate the slower decline over the window.
As the projected force falls through the light preload range, reduce the
braking applied to an inward ACT increment in a net inward chunk. The
maximum change restores the ACT's requested forward increment. The existing
admission and stop monitors check every delivered target.

The 0.10 N preload, 0.03 N contact-on level and window duration come from the
matched setup and contact monitor. This actuator feedback receives only
observed force and the ACT's own increments. The causal camera, encoder
measurements, acknowledged setpoints and seven relative A1 joint targets
follow revision 8. One checkpoint controls both doors.

Replaying the same revision 8 observations on CUDA changed nine D1
commands, including eight successive commands as support faded at 23°.
The largest increase along the panel normal was 0.094 mm per dispatch.
Seventeen D2 push commands changed. All 231 requests from the beginning of
D2's reversal through settling agreed with the previous actuator response.
Fresh Steel trials test how these corrections affect the subsequent observations.

### Matched Steel result

Revision 9 completed **1/2** centered 90%-light trials on seed 6200. D2
repeated its revision 8 finish. D1 maintained contact beyond the previous
loss at 23.23° and stopped during the push. The frozen comparator completed
2/2 at the matched starts. Both revision 9 trials passed the 2 s and 4 s
stops with zero teacher commands and zero recorded physical violations.
The separate loaded-hold score was 0/2. CUDA replay reproduced all 5,463
learned requests exactly.

| Door | Sustained opening | Final opening | Final hand gap | Observed finish |
|---|---:|---:|---:|---|
| D1 | 28.64° | 29.71° | 0.75 mm | Still in contact at 59.05 s. No withdrawal or sensor completion. |
| D2 | 41.04° | 42.70° | 45.25 mm | Opening and physical clearance persisted together for 2.88 s. Sensor replay confirmed 2.00 s clear and 36.07 mm retreat. |

The D1 material-motion check stopped the trial at 59.05 s. Over the final
two camera captures the observed panel normal turned 0.1074° and the
simulated panel turned 0.1070°. The selected material point, however,
shifted approximately **40 mm**. This estimate uses the prior measured
material-to-tool offset and the terminal tool-relative observation.
Their reported orientation difference bounds the rotational approximation
in this reconstruction to 1.46 mm. The hand traveled 0.24 mm on the final
command, and all 24 native samples in the last 100 ms carried load. The
frozen success was still pushing at 30.67° at the matched time.

Native registration support fell from eleven pairs to five between the
last two frames. The D1 tracker allocated no new track IDs over the last
28 tracker reads. The original stop receipt did not store the separate
linear and angular limits. The reconstruction and original scores are in
`outputs/evidence/a1-full-act-20261209/revision9/`.

## Revision 10 — Retain more panel landmarks during the push

Test the same revision 9 checkpoint with room for eight native batches of
30 camera landmarks per object, up from six. This gives the tracker space
to accept further measured correspondences during sparse registration.
Only five points supported the final D1 fit. The original recording does
not show whether the reference cap prevented a particular renewal.
D2 used only 158 historical track IDs across its successful trial.
Both doors use the same camera recipe and the original action, admission,
stop and finish checks. A material-response refusal now records the
measured displacement and rotation, both limits and the two acquisition
times.

### Matched Steel result

Revision 10 completed **1/2** ordinary centered trials at 90% light on
seed 6200. The same checkpoint pushed both doors past 40°. D1 cleared the
previous tracking failure and began withdrawal. D2 completed for the third
consecutive revision. Both stop windows passed on both doors, with zero
teacher commands and zero physical violations. The frozen comparator
completed 2/2. The separate revision 10 loaded-hold score was 0/2.

| Door | Sustained loaded opening | Final opening | Final physical gap | Completion |
|---|---:|---:|---:|---|
| D1 | 39.23° | 40.39° | 12.71 mm | The hand broke contact and moved away. The withdrawal monitor stopped execution before settled clearance or sensor completion. |
| D2 | 41.07° | 42.68° | 45.16 mm | Opening and clearance persisted together for 2.85 s. Sensor replay confirmed 2.00 s clear and 36.39 mm retreat. |

On D1 the last applied action still had a positive outward margin. At the
next dispatch, 65.583 s, the ACT requested a target that advanced another
0.56 mm outward from its previous setpoint. The encoders showed the hand
already withdrawing faster. The new target lay 0.23 mm inward of the
measured hand at the worst fingertip. The observation still allowed contact
at either finger, despite the physical gap. With neither confirmed free
space nor an outward request from the measured hand, the monitor stopped.
At the matched time the frozen success was at 40.55° with 22.22 mm gap.
The original scores and replays are in `outputs/evidence/a1-full-act-20261209/revision10/`.

CUDA replay reproduced every one of the 5,846 dispatched requests. Reapplying
the seven-joint rate and position limits to the requested targets reproduced
the acknowledged targets. One D1 command at withdrawal onset reached the
joint slew limit. The eventual refusal came 21 control ticks later.

## Revision 11 — Follow the measured hand during withdrawal

Keep the revision 10 motor weights, training data and camera recipe. When a
previously delivered withdrawal is unloading the fingertips and the sensor
has no positive lower force bound, compare the hand with its last acknowledged
target. If the hand, the ACT row and the remaining ACT chunk all move
outward, remove the inward normal component of the setpoint lag. The
correction is bounded by both the measured offset and the remaining
outward stroke. The measured panel normal and robot Jacobian map it to
the seven joint coordinates. The original action admission, actuator limits,
collision checks and sensor finish still apply. This feedback acts outside
the single ACT model.

Replaying both revision 10 sensor histories changed only the last applied
D1 row and the following refused row. On the refused observation the revised
target had 0.17 mm outward fingertip margin from the measured hand and
0.92 mm from the last acknowledged setpoint. All D2 requests agreed with
the parent checkpoint. These are command checks on the recorded states.

### Matched Steel result

Revision 11 completed **1/2** centered 90%-light trials on seed 6200.
The frozen comparator completed 2/2. The same ACT controlled the full
attempt on each door. Every one of the 5,816 dispatched requests was
reproduced on CUDA. Both trials passed the 2 s and 4 s stops with zero
teacher commands and zero recorded physical violations. The separate
loaded-hold score was 0/2.

| Door | Sustained loaded opening | Final opening | Final hand gap | Completion |
|---|---:|---:|---:|---|
| D1 | 39.67° | 41.03° | 22.31 mm | Withdrew under its own commands. The runner stopped at 64.983 s before sensor-confirmed clearance or settling. |
| D2 | 41.08° | 42.68° | 45.19 mm | Retained physical opening and clearance for 2.93 s. Sensor replay confirmed 2.00 s clear and 36.32 mm retreat. |

D1 had carried zero native force for the last 0.57 s. The observed
finger separation intervals still included zero. The conservative wrist
alignment estimate crossed the 5° contact limit while the monitor
reported unloading. The full-task runner checked orientation between
commands and stopped before requesting the next ACT row. It had routed
the existing per-command geometric withdrawal check only for a separate
release controller. At the matched time the frozen D1 trial was at
39.83° with 1.48 mm gap and subsequently finished at 41.95° with
51.14 mm gap. The revision 11 scores are in
`outputs/evidence/a1-full-act-20261209/revision11/`.

## Revision 12 — Check each outward ACT command during observed unloading

Use the identical revision 11 checkpoint and camera settings. The full-task
runner now lets the contact monitor defer a failed contact-orientation check
to dispatch during an acknowledged withdrawal. Before executing the ACT row,
the dispatcher requires a fresh motion admission, positive sweep clearance
and outward movement of both fingertips over the observed normal uncertainty
and one interval of panel motion. It checks the requested and bounded targets
against the measured hand and the bounded target against the previous
setpoint. Contact loss, missing evidence, unsafe force and movements that
fail the withdrawal proof still stop execution.

CUDA replay reproduced all 2,387 applied D1 requests and seven-joint targets.
At the stopped observation, the next ACT row gave outward fingertip margins
of 0.40 mm from the measured hand and 0.68 mm from the previous setpoint,
using the recorded direction bound plus one control interval of panel motion.
All three directional checks also passed with a wider 0.090 rad cone.
This replay checks the command geometry.

### Revision 12 matched result

**2/2 ordinary open-and-clear finishes.** On each training door, the same
checkpoint controlled the arm from the parked, closed-door start through
approach, contact, push, withdrawal and settling. Both trials used Steel
on Blackwell, centered placement, 90% light and seed 6200. The frozen
comparator also completed 2/2 under the matched setup. Its D2 run used an
RTX 4090. The initial seven arm positions matched the comparator on both doors.

| Door | Sustained opening under load | Final opening | Final physical hand gap | Time open and clear | Frozen final opening / gap |
|---|---:|---:|---:|---:|---:|
| D1 | 39.23° | 42.02° | 51.70 mm | 2.03 s | 41.95° / 51.14 mm |
| D2 | 41.02° | 42.71° | 45.31 mm | 2.97 s | 42.20° / 48.31 mm |

Independent sensor replay confirmed 2.00 s clear on each door and measured
retreat of 39.04 mm on D1 and 35.99 mm on D2. The physical hand position
varied by 0.07 mm and 0.14 mm respectively in the final half second. Neither
hand recontacted the panel after clearing it. Both trials had zero teacher
commands, zero recorded physical violations, and passing 2 s and 4 s stops.
CUDA replay reproduced all 2,636 D1 and 3,438 D2 requests exactly. Adding
each seven-joint request to the measured positions, then applying slew and
position limits, reproduced every delivered target within float32 rounding.

The separate sustained-loaded-opening criterion passed on D2. D1 sustained
39.23° under load against that criterion's 40.05° target. After withdrawal
the door coasted through the open-and-clear threshold.
The separate loaded-hold benchmark scored 0/2.

Neither run logged a dispatch that needed the deferred orientation proof.
In the successful D1 trial the hand reached sensor-confirmed separation
without encountering the revision 11 refusal. The recorded revision 11
replay demonstrates the corrected check on that earlier state. This pair
establishes the full-task result for one matched start per door. Repeated
seeds, varied starts and held-out doors have no revision 12 score here.

The checkpoint, two raw-recording score summaries, CUDA replays,
matched baseline comparisons and `pair-review.json` are in
`outputs/evidence/a1-full-act-20261209/revision12/`. The checkpoint SHA-256
is `ce60f72577de1610fa0f60208879ceb0b42f5db8c6941d42c91d279fe2e57285`.

### Frozen revision 12 repeatability panel

The 20 prospective Steel trials cross D1 and D2 with reset seeds 6211 and
6212 at five ordinary closed-door starts. One is centered. Two translate
the door by −5 or +5 mm along world Y with the arm parked as before. Two
rotate the parked right shoulder Y by −1° or +1° with the door centered.
Lighting stays at 90%.
The two successful seed-6200 runs are comparison recordings outside this
panel's denominator.

The archive in `outputs/evidence/a1-full-act-20261209/revision12-frozen-panel/`
captures the actual Blackwell deployment, including its ACT, source, recipes
and calibration. The recorder copy changes one CLI check to permit execution
without a matched expert loaded-hold reference. The acting and safety code and
the 42° open-and-clear criterion are frozen. Relative-to-expert loaded scores
are unavailable for these new conditions.

The independent audit checks the realized start, applied joint targets,
passive physics, sensor completion, both stop windows and teacher-command
count. Each dispatched request is also replayed on CUDA. On the two original
recordings this procedure reproduced the sustained opening, physical finish,
sensor results and both stops. Failed trials are compared with the same-door
centered success at contact or first dispatch, retaining the observed decision,
last learned request and physical state.

The initial Blackwell-only schedule was distributed before the first repeat
was scored. Blackwell keeps both centered seeds and seed 6211 at door Y −5 mm
on both doors. Elabs 1–5 share the other fourteen cases, one trial per GPU.
Each free worker takes the next case without waiting for its paired door.
Raw recordings stay on the worker. Scores, CUDA replays and failure comparisons
return to the workstation as each trial finishes.

All six hosts passed the frozen input manifest and reported matching Isaac Lab,
Newton, Warp, OVRTX and PyTorch versions. The audit identifies the host and GPU
and checks the robot file against the frozen digest. It reproduced both
original centered scores. Results now include variation across RTX 3090, RTX
4090 and RTX PRO 6000 Blackwell GPUs. The panel alone cannot isolate a hardware
effect from a seed or starting-position effect. The allocation and host records
are under `revision12-frozen-panel/fleet/` in the same evidence directory.

#### Final results

The frozen ACT physically opened the door and settled with the hand clear in
**15/20** trials, **6/10 on D1** and **9/10 on D2**. The deployed controller
recognized completion in **12/20**, **5/10 on D1** and **7/10 on D2**.
“Recognized” includes verified physical success, sensor completion and both
stop checks. “Timed out” marks physical success without sensor recognition.

| Door and seed | Centered | Door Y −5 mm | Door Y +5 mm | Shoulder −1° | Shoulder +1° |
| --- | --- | --- | --- | --- | --- |
| D1 · 6211 | Push stopped | Timed out | Push stopped | Recognized | Recognized |
| D1 · 6212 | Tracking lost | Withdrawal stopped | Recognized | Recognized | Recognized |
| D2 · 6211 | Recognized | Recognized | Timed out | Recognized | Recognized |
| D2 · 6212 | Recognized | Tracking lost | Timed out | Recognized | Recognized |

To measure the physical outcome independently of recognition, the final
review applied the frozen physical checks to all 20 terminal recordings,
measuring retreat from the last physically supported contact. It also checked
for recontact after the first clearance. The checks require at least 41.5°
retained opening, 10 mm retreat, 10 mm unloaded clearance and at least two
seconds open and clear, with the arm and door settled at the end. All 20 trials
used zero teacher commands, recorded no physical violations and passed their
two- and four-second stop checks. CUDA replay verified all 76,253 dispatched
ACT requests. Three Elab2 attempts that stopped before the first ACT command
because Point2Pose could not compile were preserved separately. Their clean
reruns each appear once in the panel.

#### How completion was missed

The frozen sensor monitor stores the hand position for measuring retreat only
if the predicted opening reaches 42° while the hand is still pushing. The
three timeout runs released contact before that forecast crossed 42°. Once
the hand withdrew, the monitor could see an open door and separated fingers
but had no stored position from which to confirm the retreat. Each run
continued to the 9,000-command limit.

| Trial | Peak forecast during contact | Final opening | Final physical clearance | Continuous time open and clear |
| --- | ---: | ---: | ---: | ---: |
| D1 · 6211 · door Y −5 mm | 41.75° | 41.77° | 53.7 mm | 106.8 s |
| D2 · 6211 · door Y +5 mm | 41.79° | 42.08° | 45.9 mm | 95.9 s |
| D2 · 6212 · door Y +5 mm | 41.84° | 42.12° | 46.1 mm | 96.1 s |

An offline check used each recording’s **last sensor-confirmed contact** as
the hand reference. All three then satisfied the sensor-only checks for
opening, retreat, separation and settling, with 39–40 mm of measured retreat.
This identifies the missed forecast as the recognition failure. The
seed-6200 centered successes recorded their forecast while loaded at 65.13 s
on D1 and 77.90 s on D2.

#### Where physical execution stopped

| Trial | First consequential divergence from the successful same-door centered recording |
| --- | --- |
| D1 · 6211 · centered and door Y +5 mm | The hand lagged the requested endpoint during supported push. The 13 mm position-response limit stopped the two trials at 32.22° and 32.91°. The reference had 7.33 and 7.44 mm of lag at the corresponding elapsed contact times. Rotation remained within bounds. |
| D1 · 6212 · centered | At 57.65 s the camera tracker lost the identity of the contact patch. It had five candidate point pairs, no registration bound and no direct view of the contact interface. Load estimation stopped the push at 26.77°. Steel still measured valid loaded contact. |
| D1 · 6212 · door Y −5 mm | Physical contact ended at 65.08 s during withdrawal. The loaded forecast reached 41.74°. The controller then refused the next request because it could no longer verify supported contact or continued unloading. At the stop the hand was 22.7 mm clear and the door was open only 40.08°. |
| D2 · 6212 · door Y −5 mm | The loaded forecast crossed 42° at 77.05 s. During withdrawal the tracker lost the material patch at 79.30 s. It had zero point correspondences and no confirmed patch identity. Load estimation stopped execution at 42.52° with an unloaded 8.5 mm hand gap. The trial never reached the 10 mm clearance and settling window. The centered success was already 11.3 mm clear at the same elapsed contact time. |

Original scores and matched failure comparisons are under `fleet/` in the
panel evidence directory. `fleet/final-review/final-results.json` joins all
20 terminal physical measurements to their frozen verdicts. It includes
the host and the original score path for each trial. The forecast
reconstructions and sensor-only checks are in the same directory.

## Revision 13 matched repeat

Revision 13 uses the frozen revision 12 ACT weights. The completion monitor
now measures withdrawal from the hand position at the **last sensor-confirmed
contact**. Recontact resets the withdrawal reference and settling timer.
Completion still requires retained opening of at least 41.5°, measured retreat,
at least 10 mm of finger clearance and a stable two-second interval. Replaying
the frozen recordings preserved the completion times of all 12 original passes.
It recognized the three physically complete timeouts at 70.42 s (D1, 6211,
door −5 mm), 81.30 s (D2, 6211, door +5 mm) and 81.20 s (D2, 6212, door
+5 mm). All five physically incomplete recordings remained incomplete.

Three execution changes address the five earlier stops.

- On the two D1 pushes that reached the 13 mm response limit, the controller
  now paces the ACT request using measured hand motion and the remaining
  position margin. Comparing the revised requests with the recorded next
  hand positions puts the two stopping commands at 12.41 and 12.39 mm.
  The physical response limit stays at 13 mm.
- On D1 seed 6212, door −5 mm, the next withdrawal command moved outward
  from the previous setpoint while one finger still moved inward relative
  to the measured hand. Accounting for one control tick of encoder motion
  made both fingertip displacements outward on that command in GPU replay.
- On D1 seed 6212 centered, registration proposed a 1.31 m jump. On D2
  seed 6212, door −5 mm, the tracker lost all point correspondences during
  withdrawal. The controller now requests geometry at 30 Hz during supported
  contact and unloading. Both trials still require a valid observed patch.
  The matched repeat below tests whether the tracker preserves patch identity.

The new Steel panel uses the same 20 seed, placement and door combinations,
each assigned to the GPU host of its valid frozen run. Evidence and per-trial
scores are under `outputs/evidence/a1-full-act-20261209/revision13/`.
The replay above uses the frozen trajectories. The following results come from
the new closed-loop recordings.

### Revision 13 results and first divergences

The same ACT with revision 13 control completed and recognized **15/20**
ordinary-start Steel trials, **6/10 on D1** and **9/10 on D2**. The independent
physical evaluator and the sensor monitor agreed on every trial. Every finish
sustained the required opening with the hand unloaded and clear for at least
two seconds, with the arm and door settled at the end. D1 finishes ended
41.70–42.93° open with 51.5–53.3 mm clearance. D2 finishes ended 41.94–43.59°
open with 45.2–49.2 mm clearance. All 20 passed both stop checks, recorded
zero physical violations and used zero teacher commands. CUDA replay verified
all 57,489 dispatched ACT requests.

| Door and seed | Centered | Door Y −5 mm | Door Y +5 mm | Shoulder −1° | Shoulder +1° |
| --- | --- | --- | --- | --- | --- |
| D1 · 6211 | Lost contact | Pass | Lost contact | Sweep refused | Pass |
| D1 · 6212 | Sweep refused | Pass | Pass | Pass | Pass |
| D2 · 6211 | Pass | Pass | Pass | Pass | Pass |
| D2 · 6212 | Tracking lost | Pass | Pass | Pass | Pass |

Frozen revision 12 had **15 physical finishes and 12 recognized finishes**.
All three former timeouts now pass in closed loop (D1 seed 6211 door −5 mm,
D2 door +5 mm on both seeds). Two previously incomplete runs gained physical
finishes, D1 and D2 seed 6212 door −5 mm. Two former passes regressed, D1
seed 6211 shoulder −1° and D2 seed 6212 centered. The physical total on
each door is unchanged.

| Failed run | First consequential divergence |
| --- | --- |
| D1 · 6211 · centered | The push progressed more slowly than the successful centered seed-6200 reference. At the same elapsed contact time as reference release, D1 was at 36.16° against 39.76°. It continued beyond revision 12’s 32.22° response stop. Native push force disappeared after 70.93 s. At 71.00 s the sensor force lower bound reached 0.018 N, below the 0.020 N contact threshold. The last setpoint moved outward from the previous setpoint but did not clear the measured fingertip sweep. Execution stopped at 40.94° with 0.4 mm clearance. |
| D1 · 6211 · door +5 mm | The push continued beyond revision 12’s 32.91° stop. Native force disappeared after 64.73 s while the successful reference was still pushing at the same elapsed contact time. At 64.80 s the lower bound was 0.011 N and the last command did not establish withdrawal from the measured fingers. Execution stopped at 41.04° with 1.9 mm clearance. |
| D1 · 6211 · shoulder −1° | At 46.28 s, 8.21° open, the sweep-and-stop check could no longer establish clearance for a cell on the positive WSG32 finger. Native contact was still valid. The same-clock frozen run admitted the motion and completed. |
| D1 · 6212 · centered | At 47.55 s, 10.01° open, the same check refused a different cell on the positive finger. Both revisions were at 10.01° with valid contact. Revision 12 admitted this motion and continued to its later tracking loss at 26.77°. |
| D2 · 6212 · centered | The hand was physically clear with the door open by 79.23 s. At 79.40 s the tracker returned zero candidate point pairs, could not identify the material patch and had no direct depth view of the interface. Load estimation then stopped at 41.84° and 12.8 mm clearance, only 0.17 s after physical clearance. At the same time revision 12 was 41.83° open and 10.5 mm clear, and went on to settle. |

On both D1 sweep refusals, the last admitted revision 13 command had much
less observed material margin than revision 12 at the same time (16 vs 155 mm
for shoulder −1°, 23 vs 156 mm for centered). The refused finger volume
overlapped occupied and unknown space in the observed map. Steel recorded
valid intended contact and no physical violation up to the stop. The logs
identify the failed clearance proof, but cannot establish the safety of an
unexecuted command. The faster camera cadence, pacing and withdrawal changes
were tested together, so their individual effects on the paired outcomes are
unresolved.

`revision13/final-review/paired-results.json` in the experiment evidence
links each trial to the corresponding frozen score. The same directory holds
the time-aligned physical, observer and sweep records for all five failures.
The seed-6200 references and the loaded-hold benchmark are outside these totals.

## Frozen A1 simulation baseline and demonstration

Revision 13 is the A1 simulation baseline for future comparisons. It fixes
the single ACT checkpoint, sensor processing, joint execution, completion
monitor, safety checks and scoring used in the 20-run panel. The deployment
code was recorded at `7bf3f2e` and the paired results at `15666f5`.
Changes to any of these components receive a new revision.

The [baseline archive](../../../outputs/evidence/a1-full-act-20261209/a1-simulation-baseline-r13/a1-simulation-baseline-r13.tar.gz)
includes both door assets, the protocol and per-run scores. Its SHA-256 is
`50064a3358452ad2215d962010764ee19a2f6ba96e12505baabe94097e7aa886`.
The archive includes restoration instructions and hashes for its external
perception weights and robot URDF.

The [D1/D2 presentation video](../../../outputs/evidence/a1-full-act-20261209/a1-simulation-baseline-r13/presentation/AlexDoor-A1-D1-D2.mp4)
uses the head-camera recordings from seed 6212, door Y −5 mm, at 90% light.
Both panels share the simulation clock. Initial inspection plays at 4× speed.
The full ACT approach, contact, push, withdrawal and settle play at 1×.
The D1 panel holds its labeled final frame from 70.33 s while D2 continues
to 83.05 s. The opening-angle traces and final hand clearances come from the
recorded evaluation. The [closing slide](../../../outputs/evidence/a1-full-act-20261209/a1-simulation-baseline-r13/presentation/AlexDoor-A1-Trial-Results.png)
shows all 20 outcomes by door, seed and starting pose. Six D1 trials and nine
D2 trials completed. The [original video layout](../../../outputs/evidence/a1-full-act-20261209/a1-simulation-baseline-r13/AlexDoor-A1-D1-D2-demo.mp4)
is available with the baseline archive.
