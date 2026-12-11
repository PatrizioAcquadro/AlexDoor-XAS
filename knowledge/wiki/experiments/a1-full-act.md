# One ACT for the full A1 cycle

Can a single policy open a door, withdraw its hand and settle from an ordinary
closed start? **Revision 13 completed 15 of 20 trials on two training doors**
in synchronous Newton Steel simulation. The controller recognized every
independently verified finish. This experiment measures repeatability on
familiar doors. Transfer to new doors and real-time execution remain untested.

## Protocol

D1 is `animated-door-1-88abf40` and D2 is `door-2738468b94d74c5f`. Each
door has two reset seeds (6211 and 6212) and five starting poses at 90% dome
light. Each perturbation changes one coordinate from center. The shoulder
change rotates the parked right shoulder about Y. Each repeat used the GPU
host of its matching revision 12 run. The six hosts span RTX 3090, 4090 and
PRO 6000 Blackwell GPUs. These trials cannot isolate a hardware effect.

After inspection, one ACT supplies seven joint-target increments from
measurements and acknowledged commands. The controller checks motion,
load, contact and the swept finger volume before dispatch. An independent
evaluator checks physics after execution. A finish requires at least 41.5°
of retained opening, measured retreat, unloading, at least 10 mm of finger
clearance and two settled seconds. Recognition also requires sensor confirmation
and both stop checks (2 s then 4 s). The matched expert **loaded hold** score
is unavailable for these new conditions. Earlier seed-6200 comparisons are
outside the panel.

## Revision 13 results and first divergences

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

| Failed trial | First consequential difference from a successful run |
|---|---|
| D1 · 6211 · centered | Slower progress than the centered seed-6200 reference. Contact disappeared after 70.93 s, before a supported retreat. At 71.00 s the lower force bound fell to 0.018 N against a 0.020 N threshold. Final opening 40.94°, clearance 0.4 mm. |
| D1 · 6211 · door +5 mm | Force disappeared after 64.73 s while the reference was still pushing. The lower bound fell to 0.011 N. The command did not clear the measured fingertip sweep. Final opening 41.04°, clearance 1.9 mm. |
| D1 · 6211 · shoulder −1° | At 46.28 s and 8.21°, the sweep check could no longer establish clearance for a cell on the positive finger. Revision 12 admitted that motion and completed. |
| D1 · 6212 · centered | At 47.55 s and 10.01°, another cell on that finger failed the check. Revision 12 continued until tracking failed at 26.77°. |
| D2 · 6212 · centered | The hand cleared at 79.23 s. At 79.40 s registration returned zero candidate pairs with no direct view of the interface. The run stopped at 41.84° and 12.8 mm clearance before settling. Revision 12 retained tracking and settled. |

On the two D1 sweep refusals, observed material margins on the last admitted
command were 16 and 23 mm versus 155 and 156 mm previously. The proposed
volume overlapped occupied and unknown space. Valid contact until the stop
cannot establish the safety of a motion that never ran.

## What changed since revision 12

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

Revision 13 kept the weights. Measuring withdrawal from the last sensor-confirmed
contact and resetting the timer on recontact recovered all three missed finishes
in replay. The 12 original successes retained their completion times and all
five incomplete recordings remained incomplete. The new closed-loop trials
also paced requests near the unchanged 13 mm response limit, allowed for one
tick of encoder motion in the outward sweep and requested geometry at 30 Hz
during supported contact and unloading. Their individual effects remain unresolved.

## Training evidence and limitations

The [full-task workflow](../topics/full-task-a1.md) describes the two data
sources, fitting stages and deployment contract. The initial audit at
`248228f` counted 245 distinct admitted recordings. Of these, 240 supplied
456,148 supervised commands and 453,673 windows. Five whole training-door
recordings supplied 16,789 validation windows. D1 had ten earlier complete
cycles but lacked a complete recent sensor-teacher withdrawal. D2 had 12
earlier and 13 recent complete cycles. No development or test door supplied
labels. Counts below precede the additional geometry holdouts.

| Training stage | D1 eligible | D1 masked in admitted sources | D2 eligible | D2 masked in admitted sources |
|---|---:|---:|---:|---:|
| Approach | 25,823 | 620 | 63,611 | 489 |
| Acquisition | 8,801 | 60 | 21,615 | 59 |
| Push | 62,928 | 3,077 | 242,215 | 4,885 |
| Hold | 4,020 | 1,124 | 4,512 | 2,275 |
| Withdrawal | 6,002 | 6,958 | 9,702 | 6,905 |
| Settle | 2,040 | 2,280 | 4,879 | 13,350 |

Inspection, injected errors and unstaged commands have zero target weight.
The local `outputs/generated/a1-full-act-20261209/dataset/manifest.json`
records membership and exclusions. The original fit at `11994b1` achieved
0.0310 mrad first-row error offline but accumulated drift during execution.
The later posture model used 43 complete successful autonomous recordings
and reserved four others. It excluded the two original comparison recordings,
though other runs shared their conditions and seed. A separate live-feedback
fit at `de685c2` finished 0/2 and was discontinued. Revision 12 first completed
both centered seed-6200 comparisons (D1 42.02°, D2 42.71°). See `bae6859`
for its repeatability audit and `2e04549` for the full ablation history.

## Replay and live repeatability

The current checkout reproduced all 9,239 ACT requests in the four locally
available D1 recordings from the original panel. Independent rescoring agreed
on all four outcomes, including the failed sweep. These are the same trials.

A separate Steel and OVRTX diagnostic at `8acf5d7` repeated inspection and the
first 12 learned commands for D1, seed 6211, shoulder −1°. At the first
decision, joint history and pooled depth matched the archived run. The
estimated contact point differed by 23.2 mm along Y. Sampled RGB frames also
differed. The largest change in requested joint motion was 0.0394 mrad.
CUDA replay reproduced the new requests exactly from their own measurements.
Both stop checks passed. The short diagnostic ended at its command limit,
before contact. Its effect on task completion remains unknown. The recording
is local to `outputs/generated/a1-readiness-20261211/bounded-d1/`.

## Frozen A1 simulation baseline and demonstration

Use the [paired comparison workflow](../topics/full-task-a1.md#compare-a-candidate-with-revision-13) to evaluate a new revision.

The freeze at `f01f713` covers checkpoint, sensor processing, joint execution,
completion monitor, safety checks and scoring. Deployment is at `7bf3f2e`
and paired results at `15666f5`. Changes to any component need a new revision.
The following files are local to `outputs/evidence/a1-full-act-20261209/`.
Git contains the report and source, while the workstation holds the payloads.

- `revision13/final-review/paired-results.json` pairs each score with revision 12.
  The same directory holds aligned observer, sweep and physics traces for the five failures.
- `a1-simulation-baseline-r13/a1-simulation-baseline-r13.tar.gz` contains
  restoration instructions, deployment, both doors, protocol, scores and
  identities of the required external perception weights and robot URDF.
  SHA-256 is `50064a3358452ad2215d962010764ee19a2f6ba96e12505baabe94097e7aa886`.
- Under `a1-simulation-baseline-r13/presentation/`, `AlexDoor-A1-D1-D2.mp4`
  pairs both head cameras at seed 6212, door Y −5 mm. Inspection plays at 4×,
  manipulation at 1×. D1 holds its labeled final frame from 70.33 s until
  D2 finishes at 83.05 s. `AlexDoor-A1-Trial-Results.png` shows all 20 trials.
  The original `AlexDoor-A1-D1-D2-demo.mp4` sits beside the archive.
