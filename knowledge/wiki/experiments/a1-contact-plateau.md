# Staged A1 control and transfer to development doors

Can a learned approach, push and withdrawal share one sensor-driven controller
across doors? The December 6 controller opened and cleared both training doors
in synchronous Steel. Its frozen development pilot yielded **0/6**. The later
[single ACT experiment](a1-full-act.md) uses a different controller and panel.

## Ordinary-start door opening

D1 and D2 are training doors. The staged policy combines an approach fitted
from five recordings, an ACT push at 19,968 updates, learned withdrawal and
sensor feedback. The same weights and sensor recipe ran on both doors.
From a closed start, **7/11** trials across seven conditions completed at
seed 6200. D1 and D2 each finished twice at 90% light. D2 also finished
centered at nominal light, at +5 mm in dim light and on the second nominal
+5 mm attempt. D1 at 85% and nominal light stopped during push. The seven
finishes included sensor recognition and both stop checks.

An opening score measures the angle sustained under valid contact for 0.5 s
against 80% of a matched reference. Open-and-clear also requires withdrawal
and stable separation. The separate loaded-hold benchmark requires continued
support. At the centered 90% start both doors opened and cleared but fell
short of loaded hold. Never pool these outcomes or count a teacher takeover
as autonomous execution. See [scoring and intake](../topics/b1-policy-pilot.md).

## Diagnosing the six-door frozen pilot

The original December 6 controller ran at centered placement, 90% light and
seed 6200. Five failures and one unavailable result remain in the denominator.
Independent reference pairs did not qualify on any door, so all six matched
loaded-hold scores remain unavailable. The local record is
`outputs/evidence/a1-development-20261209/comparison.json`. The follow-ups
below are diagnostic changes outside the frozen result.

| Doors | First limitation | What the follow-up established |
|---|---|---|
| PSX Industrial 001–004 | All stopped before contact. The observed normal gaps were 268–276 mm versus 153–162 mm in the five fitted examples. PSX001 reached the joint-load boundary, PSX002 lacked a swept-motion bound and PSX003/004 lacked support for contact-free continuation. | Independent probes reached contact on all four. On PSX003, guarded inverse kinematics re-anchored within the patch and handed off to ACT. Adding measured wrist-turn feedback yielded 42.49° final opening, 2.07 s clear and both stops. PSX004 still refused the fingertip sweep. |
| Modern Door | SuperPoint found no initial points. Depth-filtered corners recovered acquisition but consistent 3D matches disappeared under load, even with semantic identity. | The best fresh-correspondence follow-up sustained 6.41° and stopped at 7.24° with four consistent pairs where five were required. The outline study below explains the remaining ambiguity. |
| Void Frame | Steel dropped 234 rows from its 512-row articulated buffer at the first physics step. This case was unavailable. | Capacity 1,024 with the same overflow guard yielded paired references at 59.88°. Wrist feedback then yielded 41.98° final opening, 52.37 mm clearance and both stops. The separate 47.90° loaded target was missed. |

Three shifted training starts at 277–279 mm produced no contact. Material
selection or ownership stopped two, and the third refused a sweep at 35.57 mm
clearance. All six stop intervals passed. The nominal training corpus spans
only 91–179 mm and cannot supply these longer approaches by itself.

## Material tracking under load

On Modern Door the free vertical edge was measurable in **74/74** frames
from two terminal 1.8 s windows. A plane and edge fit recovered horizontal
motion within 0.93 mm. At the terminal frames the line agreed with independent
leaf motion to 0.40 and 1.40 mm while a fixed line missed by 44.79 and
50.64 mm. No second depth-supported edge fixed vertical translation. A
candidate bottom edge belonged to the floor. The result supports a horizontal
measurement only. The [perception contract](../topics/shared-door-perception.md)
still requires a complete pose.

On D1, remeasuring the selected patch, renewing sparse points earlier and
checking registration against the previous supported pose recovered missing
frames in saved data. One paired 685-frame replay restored the terminal fit
with 15 measured pairs. A different live inspection selected a patch 94 mm
away. Replay alone cannot establish a repeatable contact trajectory.

## Demonstrations and contact loss

Through the soft-light −10 mm collection, 12 of 155 completed ordinary D2
teacher reports qualified, with 136 independently scored. Twelve whole
demonstrations and five teacher corrections supplied 56,994 eligible joint
commands for 16,384 updates. The last teacher finished at 46.24° with
45.56 mm clearance. On the same training program the seventeen-source
learner stopped 24.85 mm short in its nominal trial. Additional labels did
not guarantee acquisition.

The eleven-source ACT at 9,728 updates reached the opening target on one of
five starts and completed **0/5**. Three sustained 38.69–41.79°, two lost
support near 1° and all had zero force over the last 24 physics samples.
A teacher prefix through 30.15° let a faster-feedback learner sustain 49.99°
but it never commanded withdrawal above 45°. A D2 joint displacement also
pointed the wrong way for D1 withdrawal. These failures motivated separate
acquisition, support and panel-relative withdrawal fits. A later joint push
predicted per tick sustained only 0.07° on nominal and dim D1 and 3.05° on
dim D2. Its writer remains in Git at `fa4e266`.

## Rendered illumination and timing

An early 9/10 pair-heading result covered five placements. The renderer had
already imported the dome when intensity changed, so named bright and dim
conditions produced identical inspection images. Preserve the physical
outcomes without attributing them to different illumination. Setting the
dome at creation yielded mean RGB 65.87, 69.13 and 72.15 at scales 0.9,
1.0 and 1.1 with matched pose and depth.

With absolute native anchors, a serial worker clock and GPU encoder-based robot masking, the shadow replay produced 611/625 nominal estimates on Blackwell and 583/621 dim estimates on elab4. At the 95th percentile nominal processing of the fresh capture took 20.5 ms and the absolute panel center error was 6.05 mm. The corresponding dim values were 56.7 ms and 6.68 mm. Normal error was below 0.10° at the 95th percentile on both recordings. After the first successful estimate, the 150 ms freshness test had coverage on 3,665/3,679 nominal and 3,489/3,589 dim control ticks. The longest gaps were 0.067 s and 0.300 s. Camera output was evaluated on recorded trajectories with ground truth used for scoring. Concurrent scheduling, contact uncertainty and a closed-loop motion remain unverified. See `transfer-timing-dec03/shadow-control-age.json` and the two absolute GPU replay scores.

## Competing staged policies

These small panels differ in cases and switches. Each row retains its own
denominator. A stage change uses the observed turn under contact.

| Change | Whole-cycle evidence |
|---|---|
| 18° switch, 26-source late push | 5/9 over two seeds. Dim D1 and shifted nominal D2 repeated. D1 at 85% and nominal stopped on both seeds. |
| 18° switch, 27-source late push | 2/4. Gained the 85% D1 finish but lost dim D1. Nominal D1 failed before the switch. |
| 27° switch | 4/6 across the two seeds. |
| 46-source single push | 0/4 with standard pacing and 0/4 with encoder return. |
| Distilled push | Both shifted nominal D2 seeds finished at 42.22° and 42.18°. Nominal D1 stopped at 39.64°. |
| 30-source push with shoulder feedback and wrist pacing | Nominal D1 finished on both seeds. Shifted D2 finished on 6200 but lost load on 6201. Dim D1 stopped on wrist tracking. |
| Original 32-source controller | 0/4 D1 and 2/2 shifted D2. With a new early push and five reference batches the combined comparison yielded 1/4. Using the 32-source push alone yielded 0/4. |
| Six camera batches and earlier push | 2/4. Both shifted D2 trials finished. Nominal and dim D1 stopped near 29° as the wrist lagged the door by roughly 1°/s. |

The workstation holds the evaluated bundles under
`outputs/evidence/a1-sensor-policy-20261201/`. For acquisition, load and
withdrawal ablations see `45b1ff6`, `0628f3e` and the complete experiment
record at `2e04549:knowledge/wiki/experiments/a1-contact-plateau.md`.
Use the [pilot guide](../topics/b1-policy-pilot.md) for current tools.
