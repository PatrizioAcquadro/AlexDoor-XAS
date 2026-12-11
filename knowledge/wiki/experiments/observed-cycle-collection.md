# Observed teacher collection and contact

## Whole-cycle training conditions

The teacher was evaluated on four training doors with nine conditions each. Admission required the observed approach, supported contact, opening, hold, release, ordinary stabilization and independent stopping. The final coordinator receipt records **17/36 qualified conditions** (13 ordinary, four recovery), including two previously qualified sources. D1 reached 8/9, D2 9/9, D3 0/9 and D4 0/9. The 17 sources supply 100,295 overlapping windows. No optimizer updates were performed on this cohort. Unexecuted cells, partial phases and component trials retain their own outcomes.

The final per-condition allocation, qualified sources, negative outcomes and remaining coverage are in `outputs/evidence/act-a1-complete-cycle-20261026/FINAL-HANDOFF-20261108.md` and its JSON companion at revision `aa328df`. The separate earlier 112-cell training/development acquisition used different phase scopes. Its short segments and complete cycles are counted separately in [Learned policy pilots and demonstration audit](policy-pilot-results.md).

## D3 material support

The root-anchored observed cycle reached contact and 1.333° of opening. Continued push required bounding a finite finger volume on the moving material. The measured cells and pose uncertainty could not support the whole volume. The independent stopped geometry passed review. A refusal on coverage alone does not establish a collision.

Subsequent saved-state analysis at 10.017° still found 12.882–14.733 mm worst tangential coverage deficits across four ideal layouts. The offline alternative was not adopted. Three fresh prompt alternatives produced zero masks in 12 controls. The complete D3 history and allocation denominators are in `bc8fb95:knowledge/wiki/experiments/d3-observed-cycles.md`. Local inputs, independent reviews and failed controls are under `outputs/evidence/d3-observed-cycles-20261108/{root-anchor-native-review,tangent-rotation-review}/`.

## D4 hold, release and safe stop

The PhysX contact-last nominal opened the door and held it. Separation after withdrawal remained unconfirmed, so the episode did not qualify. The closed review, per-phase measurements and separate stop audit are in `outputs/generated/d4-recontact-resolution-20261112/nominal-closeout/`.

On the first guarded Steel nominal, the tracker’s orientation support failed late in opening. On the second, the actor stopped during push when its load estimate lost a measured planar core. The report records `safety_stop_passed=true`, `task_success=false` and `demonstration_qualified=false`. See `outputs/generated/d4-release-steel-20261113/nominal-observed-01/` and `nominal-observed-02-launch/receipts/report.json` under the same root.

Revision `0f97bd2` used seed reprojections to associate measured planar support on the recorded refusal window. The historical 1,000-frame replay uses reconstructed depth pairs. Native source correspondences, whole-motion admission and a full demonstration require separate evidence. Replay and component records are under `outputs/generated/d4-planar-tracker-20261116/`. These investigations add no qualified matrix cell.

## Native Steel component comparison

On the RTX 4090, both native Steel/Warp and guarded beta2 Steel/RTX replayed the same 2,160 targets over nine seconds. Both produced 540 valid RGB-D frames, healthy joint loads and usable estimates on all 118 loaded substeps, and passed a two-second stop and four-second continuation. Steady finger–panel preload was 0.197 N on both. Peak contact was 2.34 N on native and 4.11 N on beta2. Repeating the native run with the guarded Baumgarte setting changed its peak by less than 0.001 N. The component retains the standard native solver settings.

A fresh observed D4-N component with the Warp camera admitted 642/642 motion checks, reached 0.608° and entered hold. The collector received its resource-budget stop before the service deadline. Both stop intervals passed. Recording integrity passed with zero eligible training commands. Release and stabilization were untested in this run.

Two early native OVRTX probes reached their 120-second deadline during reset. The paired reports, camera traces and Warp component report `observed-native-final/report.json` are under `outputs/generated/native-d4-review-20261123/`.

## Native OVRTX D4-N

The NVIDIA renderer log traced the first-frame wait to the Vulkan driver compiling its ray-tracing pipeline. The pipeline took 221.5 seconds on the cold D4 run and 4.2 seconds in a fresh process with the persistent cache. The 960 × 600 RGB-D frame passed the panel, contact-surround and frame visibility checks. The cold render and fresh-process logs are under `outputs/generated/ovrtx-d4-20261123/{baseline,full}/`.

The native OVRTX nominal at revision `ea6bcb7` completed inspection, approach and contact. The operator stopped the run during push at 1.355° of the required 50.146°. The two-second stop and four-second continuation passed. The recording contains no hold, release or stabilization commands and contributes zero eligible training commands. No condition was added to the matrix. The run receipt and independent recording and stop review are in `outputs/generated/ovrtx-d4-20261123/full/report.json` and `outputs/generated/ovrtx-d4-20261123/verified-cycle.json`.

## D3 moving material and raised trim

At the 1.333° native refusal, the previous command's receipt passed. The next
proposal missed the finite material bound by 0.162 mm. Substituting an
angle-matched ideal arm state with the same observations changed the deficit
by 0.0023 mm. The 29 measured pairs disagreed by up to 0.595 mm along the
panel normal and 10.768 mm along one tangent. These comparisons identify
in-plane pose and coverage as the first problems to resolve.

The parked-arm moving-door fixture produced 513/513 valid observed states.
Four ideal hand placements all had finite material support at the start.
All four failed on the saved 10°, 20°, 30° and 40° observations. All passed
at target arrival (47.77°) and failed at the held target. At 10° a separate
full subdivision found 146,370 of 240,125 negative terminal boxes more than
5 mm outside support. Subdivision boxes describe spatial extent and have
no interpretation as independent trials.

The seven original native RGB-D publications allowed a direct landmark
test. Two line intersections locate the bottom corners of the central pane
in the image. Projecting the silhouettes onto the pane produced 31.0 mm of
apparent width change and up to 29.7 mm of rigid-motion error. Depth showed
a rail protruding about 29.6 mm. When viewed from the exterior side of that
rail, its front lip hides the recessed seam. An offline estimate intersected
the ray with the measured front plane on that side and transferred only the
horizontal coordinate to the pane. The bottom rail supplied the height.
The RGB-D estimator used the camera pose, visible sides and measured depths.
An independent train-door hinge and synchronized angle scored the result.

With the selected seed and color cutoff, the corrected width varied by
1.69 mm. The maximum rigid-motion error was 3.07 mm for the left corner and
2.52 mm for the right. Four color cutoffs on the same recordings gave a
maximum of 3.19 mm across both corners. Occluding the lower rail in an image
control displaced the apparent corners by 32 and 46 pixels while the old
and new masks still overlapped by 90%. The synthetic boundary had measured
pane depth on both sides. The real lower rail had a median exterior offset
of 5.2–10.1 mm. Instance identity, an actual depth boundary and front-face
visibility must accompany any operational landmark. This retrospective
single-view experiment establishes neither a calibrated error bound nor
material support on the fingers.

A paired numerical experiment replayed all seven native observations over
the four original ideal joint layouts, including the fingertip and stop
volume, at the original control interval and aging. The baseline reproduced
the archived failed cells and margins to numerical roundoff. Updating only
in-plane translation with the measured corners moved the result from **8/28
to 9/28** supported placements. No layout passed all seven observations.
To measure the value of better translation evidence, two offline variants
capped only the dynamic position uncertainty term. An assumed 8 mm cap gave
**24/28**, including all seven observations for layouts 1, 3 and 19. An
assumed 4 mm cap gave **28/28**. The cap values are sensitivity inputs.
No operational tolerance changed. The independent validation below tested
that remaining assumption against new views and complete stop volumes.

The native-depth measurements, negative control, coverage comparisons and
scripts are under `outputs/generated/d3-d4-collection-diagnosis-20261123/`.
The original snapshots and ideal joints remain in the archived D3 sweep
and height-backoff model on elab2.

### Independent D3 views and material identity

The September engineering recordings of the same training door supply a
second camera view with a moving gripper. At the closed reference the head
camera was 91.7 mm and 9.18° from the November 8 sweep view. The nominal
and dimmer recordings share the same mechanical trajectory. The perturbed
recording used 0.838 times nominal light intensity and a recorded color
change. Their held phase began above 57°, after crossing the collection
goal of 47.77° during push.

A causal replay latched the selected SAM3 instance after inspection. Each
RGB-D measurement required a mutually dominant pane component, two upright
borders, a lower border with measured relief and, on the occluding side,
a coherent raised face. The actor supplied camera calibration and native
depth. The offline scorer used the synchronized train-door angle and hinge
after measurement. The candidate uncertainty propagated the line-location
bands, pane depths and front-face spread through ray/plane intersection.
The displacement estimate carries the localization uncertainty of the seed
and current measurement. This envelope is conditional on correct identity.

Under nominal light the prototype measured 190/254 post-inspection samples.
Under perturbed light it measured 188/254. On the 189 and 187 non-reference
measurements, maximum midpoint errors were 2.47 and 2.61 mm. All measured
pairs matched the central opening in a separate mesh-based identity check.
The prototype refused the nearest target crossing and all 15 held samples
in each recording. The latched semantic ID was present throughout. A
scoring-only search on the local measured RGB-D recovered the corners in
22/64 and 24/66 refusals. These are lower bounds on unnecessary refusal.

The original volume replay compared layouts 1, 3 and 19 at seven poses.
The existing estimator supported all three at start and arrival and none at
10°, 20°, 30°, 40° or the held target (6/21). The landmark estimate anchored
to the original 34 s map acquisition needed 14.65–16.21 mm of translation
radius. Preserving the measured rotation uncertainty about that landmark
gave 0/21. Carrying the new radius at the old registration pivot as in the
November sensitivity calculation gave 1/21, layout 1 at hold. Both the first
and last ideal hold joints were checked against the held observation. A
zero-localization-error sensitivity at the landmark supported all 21 cases.
This diagnoses the cost of localization independently of the finite fingers,
stop volumes, pose age, calibration, motion and contact-normal requirements.

An independent RTX 4090 Steel/OVRTX fixture supplied the missing held view
at exactly 47.77°. Its parked camera differed by 42.8 mm and 4.84°.
A sparse seven-capture test first latched an ID at 30°. Restoring the full
34 s inspection selected SAM3 ID 1, an automatically conditioned interior
reference pixel and a native Point2Pose patch. All seven checkpoints had
valid native pose support. The midpoint error across the six changes was
at most 1.32 mm. The ordinary collector uses the native patch and its
uncertainties. The parked fixture sent zero task commands.

On that independent sweep the existing finger and stop replay supported
all three layouts at start and 10°, and none at 20°, 30°, 40°, arrival or
hold. The landmark estimate with its measured radius and rotation lever
supported 0/21. The zero-localization-error sensitivity supported 21/21.
The 20° orientation certificate was one publication older than the image.
Replay retained its 50 ms age and accounted for the pivot displacement
during that interval. Acquisition, angle and hold of the fixture supply
observational evidence only.

Controls refused all 23 cases with missing junction depth, coplanar
apparent edges, clipped rails, competing panes or mixed front depth where
the raised face was required. Two controls with irrelevant exterior depth
variation kept the correct estimate. A transverse foreground bar with real
positive relief produced a wrong junction in all five paired component
tests. Sending the altered videos through causal CUDA SAM3 reproduced the
failure in 6/6 samples during push and 6/6 at closed reference acquisition.
The wrong edge shifted the midpoint by 148–151 mm with a paired envelope of
11–15.5 mm. On 13 synchronized snapshots a previously established clean
Point2Pose reference contradicted all 13 inserted bars and admitted all 13
clean midpoints in a separate consistency check. First acquisition still
needs an independent witness to which rail was seen.

The ordinary-start D3 nominal stayed gated. No observation correction or
uncertainty cap entered the collector. D3 remains 0/9 and the matrix 17/36.
The cheapest discriminator is a paired replay of the saved clean and
bar-obscured seed frames using rail continuation into an adjacent aperture,
followed by the gripper-occlusion cases and the same full-volume check.
The evidence and pose-by-layout results are in
`outputs/generated/d3-independent-trim-20261123/REPORT.md`.

## D4 release at full opening

The earlier PhysX nominal delivered 12,580 push, 180 hold and 37 release
commands. Both observed fingertip separation intervals still included zero
at the last release observation. Their lower limits were −11.6 and −13.1 mm.
The next command was absent. A different guarded Steel component completed
hold, release and stabilization with 1,963 motion admissions, using a 3°
opening target and a different retreat endpoint. The first full guarded
Steel nominal stopped on orientation late in opening. The second lost
measured planar support at 7.31°. The current OVRTX run history has yet to
demonstrate those windows continuously.

A command-geometry replay used both distal faces, an archived 51.21° hold
pose and the preceding achieved retreat pose. Over the ordinary six-second
release, the ideal first half moved both faces outward or held them. During
subsequent rotation, at least one point could move inward by up to 0.031 mm
per tick under a 5° normal cone, while retaining at least 25.6 mm outward
displacement from its own starting position. This makes confirmed absolute
separation and its persistence through rotation the relevant next measurements.
The fixed reference, ideal servo and static plane in this calculation supply
no observed gap or stopping result. See `release_geometry.json` in the
diagnosis directory.

## D4 collection timing

The November 23 OVRTX baseline spent 1,470.8 of 2,055.0 wall seconds in
per-command motion admission. It checked 874 proposals and delivered 873.
The 180 contact and 333 delivered push proposals issued 70 robot coverage
queries each. The other 584.1 seconds include startup, sensing, physics,
recording and stopping. The renderer's one-time shader compilation has a
different remedy from the per-tick cost.

Nine archived, clock-audited D4 proposals covered nominal and perturbed
admissions and refusals. The replay ran each five times on the RTX 4090.
It excluded a tenth state with a source clock later than its action. The
workspace change preserved all four admissions, all five refusals, reasons
and action proposals on every repeat. Seven cases had identical diagnostics.
Two used different valid witnesses or query counts. The three warm unprofiled
calls per case totaled 11.53 seconds before and 6.20 after (1.86×).
The nine cold calls took 10.21 and 10.17 seconds. The fifth call in each
case was profiled and excluded from timing. In one nominal warm profile,
673 uncached background calls and 5,060 historical view checks fell to a
short branch recheck. Remaining costs included convex background projection
and finite material queries. Replay costs apply to those states and do not
measure the wall time of a complete demonstration.

One matched native OVRTX prefix used the full 50.146° goal, seed 6200,
the ordinary start and a 44.4 s diagnostic budget. The changes in revisions
`94f7436` and `c053015` preserved all 601 admission outcomes on shared
command clocks. Numerical trajectories differed slightly. Maximum door-angle
difference was 0.00014°, and maximum force difference was 0.10 N.

| Wall-time measurement | Original | Optimized |
|---|---:|---:|
| Motion checks for 360 approach commands | 357.0 s | 312.2 s |
| Motion checks for 180 contact commands | 369.3 s | 310.1 s |
| Motion checks for the first 61 push commands | 123.4 s | 107.6 s |
| Sampled approach start to 1 s into push, including sensing and execution | 16.86 min | 14.87 min |
| Sampled first camera clock to the same endpoint, including inspection | 21.29 min | 19.60 min |

The fresh process took 20.88 minutes including setup and stopping. Its last
scored push state reached 0.371°. The command file contains 61 push targets,
and the phase evaluator scored 60 push intervals before the budget stop.
Recording integrity passed. Independent stop replay covered 480 and 960
consecutive physics steps with healthy feedback and zero forbidden substeps.
The optional tracker stream captured 1,333 publications, 313 with native
objects, and 8,266 source/current point pairs. The full goal, release and
stabilization remain untested on this prefix. It contributed zero eligible
training commands. See `matched-prefix.json` and `verified-prefix.json` in
the diagnosis directory.

The next native D4 measurement should cover the previously failing early
and late push observations and ordinary full-angle withdrawal. Retain the
native correspondence stream and collect a profile of representative *live
push* commands. The closed numerical profile points to convex background
projection and finite material queries. Compare cold/warm work, the fixed
60 Hz command stream and complete stop evidence on the same prefix. Track
wall and GPU hours including failed runs per new qualified condition when
the first positive supplies a denominator.
