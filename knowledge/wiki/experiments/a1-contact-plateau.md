# Why sensor-only ACT loses contact on D2

The eleven-source ACT checkpoint at 9,728 updates completed 0/5 ordinary starts. Three trials sustained 38.69°–41.79° of controlled opening. Two lost support near 1°. Each had zero fingertip force over the final 24 physics samples. This investigation compares each failure with a successful teacher at its lighting and placement, then tests what the same frozen policy predicts on successful sensor histories. All results are from the D2 training door in Steel. [[policy-pilot-results#Sensor-only A1 simulation]]

## Where the trajectories diverge

| Measurement | Result | Interpretation |
|---|---|---|
| Approach at the same distance from the panel | The wrist heights differed by at most 0.27 mm at the first commanded tick. At 100 mm from the panel the learner was 7.15–8.85 mm lower in all five trials. At first physical contact it was 7.60–14.51 mm lower and had 1.60°–2.21° more orientation error. | The trajectories diverged before contact. The fingertips remained inside the usable panel area. Height alone does not establish the cause of failure. |
| Seven measured joint angles at 38°–38.8° opening | For the three learners reaching this interval, the median RMS distance to the closest successful training posture at a matched opening was 2.12°–2.25°. Among the successful trajectories, leaving each one out, the median was 0.25° and the maximum was 0.92°. | Late pushing took the learner into a configuration poorly represented by its demonstrations. These distances describe coverage on D2. |
| Fingertip contact and recovery labels | Successful pushes could carry almost all load on one finger. Of 27,102 eligible push commands in the eleven-source corpus, zero followed 100 ms of fully unloaded fingertips. The four qualified teacher corrections began at 0°, 0°, 1.41° and 1.46°. | A two-finger load requirement would reject valid behavior. The corpus contains no demonstrated response to the late learner losing support for this long. |
| Delivery of the predicted A1 action | For all 2,239 executed learner commands above 30°, the controller's acknowledged target matched the requested delta plus measured joint position within 0.000001 rad. In nominal light at 35°–39°, median inward target speeds across the six commands after replanning were 7.0, 3.3, 2.6, 1.8, 2.0 and 2.7 mm/s. The matched teacher gave 5.2, 7.7, 5.2, 4.8, 4.3 and 4.5 mm/s at the corresponding tick positions. | The requested motion itself weakened after the first command. Dispatch clipping cannot explain the measured late slowdown. A shorter interval between fresh predictions is under test. |

The joint comparison uses the nearest training sample within the same opening interval, without weighting the seven coordinates. Adjacent samples from a trajectory are correlated. The comparison establishes the size of the departure relative to successful examples. A low wrist alone is insufficient to predict failure, since a teacher also completed a correction from a low posture.

## What the same policy commands on successful observations

GPU replay used the checkpoint and its causal head RGB-D, encoder, joint torque and acknowledged setpoint histories. Seven ordinary demonstration recordings were part of its training set. Two successful −5 mm recordings were new to this checkpoint. Physical opening and teacher phase selected the 495 decision points for analysis and were unavailable to the model. The table scores the first predicted action relative to the last acknowledged target, projected on the panel normal. It uses measured joint position only at the decision time.

| Interval | Successful teacher | Frozen ACT |
|---|---:|---:|
| Late push at 35°–40° | 72/72 inward | 69/72 inward |
| Last 0.4 s before withdrawal | 36/36 inward | 24/36 already outward |
| Established withdrawal, 0.3–1.2 s after onset | 72/72 outward | 67/72 outward |

The sixth predicted command was outward in all 72 established-withdrawal decisions. This endpoint calculation uses the intervening teacher encoder readings. The first-command counts above avoid that assumption. Neither calculation measures physical clearance.

In 144 paired sensor-history swaps between late pushing and established withdrawal, replacing RGB-D alone produced a median 0.03 of the change in output along the full push-to-withdrawal command difference. For torque alone it was 0.19 and for encoders plus acknowledged targets it was 0.56. The values summarize responses to these specific swaps, can interact, and do not measure the overall importance of a sensor. They support testing phase transitions with fresh observations in closed loop.

## Physical withdrawal after a teacher approach and push

At −5 mm nominal, elab2 replayed 3,300 joint commands from its successful teacher, with fresh sensor observations and the ordinary motion checks. The prefix ended at 45.13° opening. ACT then issued nine joint commands over 0.15 s. Its target began to retreat but remained ahead of the measured hand along the push direction on all nine ticks. The teacher's target had crossed behind its hand by tick four. At tick nine the learner had 0.49 mm of physical separation and the teacher had 1.28 mm. The learner lost load, stopped at 45.23° and passed both independent stops. The teacher continued to 45.56 mm clearance. The handoff supplied no training labels. At the last teacher-prefix tick the handoff and original teacher differed by 0.08° of opening and 0.12 mm of hand separation. The live sensor-based monitor agreed with the physical direction check. By the ninth tick the teacher had a +1.06 mm margin for moving the fingertips outward from their measured pose. The learner last delivered a −0.21 mm margin, even though its setpoint had moved outward relative to its own preceding setpoint.

This isolates a second difficulty during release initiation, even after assistance through the push. A matched repeat moves the handoff 18 commands later. At that point the source teacher already had 4.76 mm of clearance, below the evaluator's 10 mm release criterion. If the longer prefix reproduces this state and ACT completes withdrawal, that isolates initiation from continuation in this condition. A failure before any ACT command would instead implicate prefix repeatability.

## Experiments that distinguish the remaining causes

- Nominal and bright +10 mm starts use the same checkpoint and host as their ordinary controls. Once torque confirms contact and RGB-D first indicates at least 25° opening, they request a fresh prediction every three commands instead of six. Compare the pre-switch trajectory, contact duty, controlled opening, clearance and retention. A longer push without clearance is a component improvement.
- For corrective training, the missing observations are the arm positions and weak or intermittent load reached by the learner before it stalls. Target takeovers while the teacher can still recover support. Count only qualified observed corrections as imitation labels. Neither the 100 ms diagnostic window nor a teacher wrist height is an added control limit.
- Thirteen-source ACT stopped 32.95 mm before contact on its first nominal start. A twelve-source model trained from fresh initialization for 2,048 updates to predict a correction to the tracking offset also stopped before contact, 87.05 mm from the door. Both recorded zero load and two passing stops. Their free-space forecast refusals are a separate mechanism from the five measured contact losses. The matched fresh direct-action control is required to compare representations. [[topics/b1-policy-pilot]]

The reference implementation for these comparisons is `8f47e52`. The measurements and per-episode tables are in `outputs/evidence/a1-sensor-policy-20261201/` under `plateau-approach-at-matched-gap.json`, `plateau-training-support-and-fingertip-dynamics.json`, `plateau-checkpoint-on-expert-states.json` `plateau-expert-replay-summary.json` and `plateau-withdrawal-observed-intent.json`. The terminal records are in its `resume-reports/` directory. The analysis and diagnostic recipes are in `outputs/generated/a1-sensor-policy-20261201/fleet-inputs/plateau-dec03/attribution/`.
