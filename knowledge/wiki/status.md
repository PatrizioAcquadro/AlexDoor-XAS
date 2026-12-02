# Project status

AlexDoor-XAS runs fixed-base Purdue Alex003 door manipulation in simulation. The frozen B1 corpus contains 32 qualified doors across 12 families, split into 19 training, six development and seven sealed test identities. Standard engineering collection and door qualification use native Steel/Warp. D4 uses the same native solver with OVRTX for observed collection and supports bounded Warp components. The source checkout also supports recorded perception diagnostics, observed teacher collection, dataset preparation, ACT/Diffusion training, checkpoint replay and evaluation. [[topics/system-architecture|Workflows and consumers]]

| Question | Measured outcome |
|---|---|
| Can the observed teacher complete whole cycles with variation? | **17/36 training conditions qualified** across four doors. D1 achieved 8/9 and D2 9/9. D3 and D4 each remain at 0/9. [[experiments/observed-cycle-collection]] |
| Can a sensor-driven A1 demonstrator supply complete training episodes? | **1/132 completed teacher reports qualified**, including 113 independently scored. The dim D2 demonstration kept the door above 45° through withdrawal and stabilized with 36.59 mm clearance. Three further trials with a six-second trapezoidal withdrawal reached 45° and stopped at 1.38–1.74 mm of clearance. [[experiments/policy-pilot-results#Sensor-only A1 simulation]] |
| Can a learned controller finish the task? | The earlier audited temporal ACT-A1 campaign achieved **0/22 full learned completions**. On the new single-demonstration D2 task, ACT opened the door in **0/3 lighting trials at 128 updates and 0/3 at 1,024 updates**. The hand stopped before contact at 30.38 mm and 7.71 mm, respectively. [[experiments/policy-pilot-results]] |
| Did guarded D4 Steel execution stop safely? | The second nominal stopped during push when load estimation lost measured planar support. Its safety stop passed. The task and demonstration both failed. [[experiments/observed-cycle-collection]] |

## Open work

D3 remains gated on moving-panel translation. The raised-trim correction gave at most 2.61 mm of midpoint error on measurable samples from a separate trajectory recorded under two lighting conditions. It refused both target crossings and all 30 held samples. A competing raised edge could also supply a confident wrong match. The measured uncertainty failed finite finger and stop coverage on the original three candidate layouts. Test material identity at first acquisition and localization under gripper occlusion before another nominal. [[experiments/observed-cycle-collection#Independent D3 views and material identity]]

D4 needs continuous observed push through the previously failing windows, separation during full-angle release, stabilization and independent stopping. A bounded native OVRTX run preserved all 601 early motion admissions and reduced approach-through-early-push wall time from 16.86 to 14.87 minutes. Both stop intervals passed. The earlier operator-stopped nominal remains the longer OVRTX observation at 1.355°. [[experiments/observed-cycle-collection#D4 collection timing]]

General A3/A4 perception and contact admission, a matched Phase 6.2 dataset and the Phase 7 comparison remain open. The sensor-only A1 campaign is collecting additional ordinary-start demonstrations across three lighting conditions. The sealed test set remains closed. Physical robot execution has not been qualified. [[implementation_phases/phase-6-perception-actions-and-demonstrations|Phase 6]] · [[implementation_phases/phase-7-training-and-generalization-evaluation|Phase 7]]
