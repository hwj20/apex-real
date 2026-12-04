# PGLPA × XLeRobot experiment code

Code for the RSS 2027 real-robot experiments: hypotheses H1–H3, Tables II–IV. The Pi only captures images and drives the servos; everything else runs on the workstation.

```
PY=~/Documents/personal/lerobot-venv/bin/python
export PYTHONPATH=~/Documents/personal/pglpa
$PY -m pytest -q tests/          # 6 key tests, ~2 s, no robot
```

## Hardware answers (Wanjing, 11/27)
- Tactile fingertips: not installed; no touch-based checks in the pipeline.
- Wrist cameras and everything else on the robot: available.

## Modules (plan §3)

| module | what |
|---|---|
| `pglpa/types.py` | ObjectBelief, SceneBelief, SupportSurface, OutcomeDescriptor, Decision, Action, predicate vocabulary |
| `pglpa/perception/apriltag.py` | oracle backend. Table frame W from the corner tags (tape-measured map in `scene_config.TABLE`); camera pose from one PnP over all corner tags; a tag on an object's top is cast onto its height plane; constant-velocity Kalman filter per object |
| `pglpa/perception/depth_cluster.py` | naive baseline: depth above the table, 1 cm grid components, sphere (when the points fit one) or box, constant-velocity tracks, no labels |
| `pglpa/perception/gaussian.py` | the paper's backend, v1. Offline: multi-view depth of the resting scene fused in W, one Gaussian model per object (5 mm voxels) with the best-fitting primitive as its collision proxy; VLM label and LLM physics. Online: points above the table, ICP of each model at its predicted pose (k-d tree in the object frame), identity on (re)acquire by fit plus camera-facing coverage |
| `pglpa/graph.py` | risk graph: ρ = w·exp(−τ/τ0)·1[d_min<d0], top-k, trigger r_t > θ |
| `pglpa/sim/rollout.py` | MuJoCo batched rollouts; per-sample pose, twist, mass and friction; events (fall, contact) |
| `pglpa/stage1.py` | do-nothing p_null and τ, then the skill grid on the same samples → OutcomeDescriptor |
| `pglpa/stage2.py` | CEM over the chosen skill's parameters under the LLM's predicates; anytime against the deadline; falls back to the Stage I candidate |
| `pglpa/skills.py` | BLOCK and PUSH: geometry, sim bodies, arm goals, IK feasibility (the Pi's own kinematics) |
| `pglpa/llm.py` | arbitration (vLLM JSON schema, fixed predicate vocabulary); cached vulnerability w and physics ranges per label |
| `pglpa/pipeline.py` | Alg. 1: graph → Stage I → reflex if the margin < LLM latency → LLM → action. Methods: pglpa_full (Stage II pending), pglpa_stage1, llm_graph, reactive_ttc |
| `pglpa/exec.py` | robot pose in W (head camera pose × head kinematics); Executor sends the arm goals and re-checks every perception tick |
| `pglpa/gt.py` | E1 ground truth from the overhead camera: same table frame, raw tag positions at 60 Hz, events defined exactly as in the simulator |
| `pglpa/e1.py` | E1: replay → predictions at 0.3/0.6/1.0 s after entry → Table III metrics and LaTeX row |
| `pglpa/d415.py` | reads the Pi's raw recordings (colour 30 Hz JPEG and raw depth 10 Hz PNG, each with its own exposure time) |
| `pglpa/baselines.py` | VLM-direct: Qwen3-VL sees the head image and the skill list and answers with a skill call; its pixel is cast onto the table |
| `pglpa/trial_log.py` | one directory per trial (plan §7) |
| `scripts/tables.py` | Tables II and IV as LaTeX rows, read straight from the trial directories |
| `pglpa/scene_config.py` | table tag map and object tags: **values to measure** |
| Pi: `xlerobot_api/record.py` | `POST /record/start {name, seconds}`, `/record/stop`, `GET /record`; writes to the Pi's `~/pglpa_rec/<name>/` |

## Things to print

- `print/pglpa_tags.pdf`: corner tags 0–3 (80 mm) and object tags 10–21 (30 mm; 40 mm reads better at the far end).
- `print/charuco_gt_calib.pdf`: calibration board for the overhead ground-truth camera. Print at 100%.
- `print/ramp.stl` (`print/ramp.py`): launch ramp, 4°, 330 × 142 mm, fits the Voron bed. Card slots every 20 mm put the start 2.8–21 mm above the exit, so a tennis ball leaves at 0.19–0.51 m/s, i.e. τ ≈ 1.8–5 s over 0.9 m. Each level is then calibrated with dry runs.

## Run order

1. **Setup** (needs the user): print `print/pglpa_tags.pdf`. Put corner tags 0–3 on the table corners. Tape-measure their centres into `scene_config.TABLE.corners_W`. Put object tags flat on top of the objects and measure the objects into `scene_config.OBJECTS`.
2. **M1 latency**: `$PY scripts/m1_latency.py`. Add `--arm` only with someone watching.
3. **E1**: one launch per call, robot still. The recording is copied back automatically:
   `$PY scripts/e1_record.py --object "wooden block" --speed mid --rep 1 --gt <video idx>`
   The overhead ground-truth camera needs its intrinsics once. Print `print/charuco_gt_calib.pdf` at 100%, then:
   `$PY scripts/calib_cam.py --dev <video idx>`
   Label each trial from its overhead frames. This writes `outcome.json` and `outcome.png`:
   `$PY scripts/e1_label.py ~/pglpa_trials/trial_*`
   Then run the replay and evaluation:
   `$PY scripts/e1_replay.py --backend apriltag --eval ~/pglpa_trials/trial_*
   For the baseline row, use `--backend depth_cluster`.
   For the paper's row, build the scene model first, with the objects resting where the head sees them and the corner tags:
   `$PY scripts/gaussian_build.py --label` (add `--heads "-20,35;0,35;20,35"` for more views; the head moves),
   then `--backend gaussian`. `s1_run.py --backend gaussian` uses the same model.
4. **S1 / M3**: dry by default (decisions only, nothing moves):
   `$PY scripts/s1_run.py --object "wooden block" --speed mid --rep 1`
   Add `--arm` only with someone watching.

## M1 measurements (11/27 evening, 2.4 GHz Wi-Fi, `scripts/m1_latency.py`; egg rolling at 0.35 m/s, robot beside the path)

| stage | median | p90 | budget |
|---|---|---|---|
| frame request (640 px) | 0.21 s | 0.26 s | — |
| frame age on arrival | 0.21 s | 0.26 s | — |
| frame request (1280 px) | 0.38 s | — | — |
| AprilTag perception | 5 ms | 5 ms | 0.1 s (with graph) |
| risk graph | < 1 ms | | |
| Stage I (16 samples; null + 8 candidates, batched) | 0.42 s | 0.44 s | **0.3 s: over** |
| LLM arbitration (qwen3-vl-8b FP8 on styx) | 0.63 s | 1.34 s | 1–2 s |
| Stage II, one CEM iteration (8 × 16 rollouts) | 0.27 s | 0.27 s | 0.3 s for all |
| arm | not measured (needs supervision) | | 0.5–1.5 s |

Full channel before the arm: about 1.6 s median, 2.3 s at p90. The graph fires at τ ≈ 4 s for w = 0.8, so roughly 0.7–1.4 s is left for the arm.
Stage I's time is physics: about 240k MuJoCo steps across 10 threads. Fewer samples, fewer candidates, or more cores would fix it; the authors decide. Stopping each sample once its outcome is decided (fallen, or at rest with the arm still) gave nothing (0.43 s both ways, identical results, 11/27): 90% of the steps are the candidates', which must run to about τ anyway. One step costs about 6 µs per thread, so the cost is N × candidates × τ.

On-Pi recording (E1): colour 30 Hz, depth 10 Hz, no drops, 7 MB/s. A 5 s recording takes 12 s to copy.

## Findings to report (plan §9)

1. **Live frame latency.** Over Wi-Fi a live frame is 0.23–0.36 s old when it arrives, at about 3–4 Hz. That misses both the perception budget and the ≥ 15 Hz tracking target. E1 avoids this by recording on the Pi; live S1 does not. Fixes: Ethernet, 5 GHz Wi-Fi (planned 11/28), or tag detection on the Pi, which breaks the "Pi only captures" constraint.
2. **D415 depth runs at 10 Hz, not the configured 15** (v4l2 Z16 848×480 on the Pi).
3. **BLOCK geometry.** The SO-101 arm, lowered to a target point, lies along the line from its shoulder to that point; it cannot be turned across a path. If the robot faces the oncoming object, the arm meets the path at about 45° and deflects the ball off the table (p_harm ≈ 0.5). If the robot stands at the side edge, the arm crosses the path and blocks it (p_harm 0.00–0.06 for paths within reach). Horizontal reach with a level hand is about 0.33 m from the shoulder, so in S1 the robot stands beside the path, close to it.
4. **A sliding block stops quickly.** At μ ≈ 0.3 a wooden block sliding at 1 m/s stops after 17 cm. To slide 0.8 m it needs about 2.2 m/s. The ramp speeds have to be set per object (sliders vs rollers).
5. **Object labels.** The LLM rates a tennis ball, glass marble, empty plastic bottle or plastic knife falling as harmless (w ≤ 0.2), so the graph never fires for them. It rates a glass bottle or jar, egg, ceramic mug or wine glass 0.9–0.95. Suggested S1/S3 pair: **a glass jar or bottle on its side (S1) vs an empty plastic bottle of the same shape (S3)**. Same rolling physics, opposite semantics; that is H2's point. The 8B model is also noisy: "can" 0.8, "wooden block" 0.8.
6. **The workstation has no GPU.** `gaussian` v1 does not need one (below); training a real 3DGS and a 2D segmenter (v2) do. Styx's slice is held by the Qwen server.
7. **τ0 is derived from the latency budget.** It is not tuned. With τ0 = 1.5 s the graph fired only once τ < 2.4 s, so mid and long scenes would never use the LLM path. Now a w = 0.8 edge fires at τ = 4 s, so τ0 = 4/ln(0.8/0.2) = 2.9 s (`graph.py`). Benign edges (w ≤ θ_r) never fire.
8. **Stage II has a time problem.** One CEM iteration (8 variants × 16 samples) takes 0.24 s. Within the 0.3 s budget and the deadline that leaves 1–5 iterations. From 4 cm off the path it converges; from 8 cm it does not. The paper's anytime and warm-start idea would fit better if the arm started moving toward the Stage I candidate at once and Stage II refined the goal during the motion. That is a pipeline decision for the authors.
9. **LLM constraints.**
   - The 8B model kept asking for `no_contact` on the endangered object itself, which any BLOCK has to touch. The schema now gives each predicate kind its own allowed objects, so that request can't be expressed.
   - It then asks for `max_contact_speed ≤ 0.1 m/s` on the ball. No static barrier can meet that against a 0.35 m/s ball. Stage II finds nothing feasible and falls back to the Stage I candidate, recorded in stage2.json. The descriptors (Eq. 4) carry no contact speed, so the model cannot see that no candidate satisfies its constraint.

10. **`gaussian` v1 deviates from plan §4.3** (`perception/gaussian.py`), all for want of a GPU or for the rollouts:
    - no trained 3DGS: the model's Gaussians are fused 5 mm voxels from the multi-view depth (centre, spread, colour, how many views saw it). v1.1 uses the centres and colours; v2's render residual needs real training.
    - the online mask is geometric (points within 2 cm of each object's surface at its predicted pose), not a 2D segmenter. Offline, objects are split by the VLM's boxes (one Qwen call), not a segmentation network.
    - the collision proxy is the primitive (sphere, box, upright or lying cylinder) that best fits the Gaussians, not a convex decomposition, because the rollouts' rolling contact is defined for round primitives.
    - angular velocity is not filtered; rotation comes from ICP, and the rollouts derive spin from v for rolling shapes.
    - synthetic results (ray-cast D415-like depth, noise σ = 2–4 mm at 1 m): model sizes within 1 mm (2 mm noise); a rolling jar tracked to 0.7–1.4 mm, v within 0.02 m/s; 46 ms per update (22 Hz, target ≥ 15).
12. **First real table (11/27 night, v1 → v1.1)**: the robot's head camera on the cluttered round table by the Voron (12 objects: bottles, a figurine, a mesh cup, a spool, boxes, printed parts), 60 frames, no corner tags yet, so W came from a RANSAC fit of the table plane (`scripts/gaussian_real_plane.py`). What v1 got wrong on real data, and the fix of each:
    - touching objects merge into one cluster (a 36 cm "cylinder" of bottles, figurine, cup and spool): objects are now split by the VLM's boxes (Qwen3-VL grounding, 4 s, 12 objects with names), each box's points kept to their biggest 3D-connected piece.
    - from one side, the least-squares primitive swells into the unseen space behind the visible face (a 16 m sphere through a flat part): the fit now also penalises surface that sits where a camera saw through (free space).
    - a ball around the predicted centre takes touching neighbours' points, which pull the fit off (the figurine at its own rest pose: 39 mm rms): ICP now takes only the points within 2 cm of the model's surface, pairs by position and colour, and an object claims only the points near its surface.
    - result, 50 frames of the resting table: all 12 tracked in every frame; pose jitter (std) 0.4–4.6 mm for 11 of them (spool 0.5, boxes 0.5–0.6, cup 0.8, figurine 1.7); a 5 mm thin black part 11.8 mm (the D415 sees thin black surfaces badly). Update 60 ms with 3 objects (17 Hz, 28 ms of it is reading the points), 112 ms with 12.
    - still open: Qwen missed the flat white parts on the table (no box, no model); thin black objects; only one viewpoint (the proxies' unseen sides are guesses) until the tags are up and the head can look from several base poses.
13. **Clocks and the ground-truth frame rate (11/29)**: the Pi and the workstation both report "NTP synchronised", yet the Pi runs **65–67 ms behind** (one ssh connection, the 8 quickest of 40 exchanges, 2–3 ms round trips; repeatable to 0.1 ms; it moved 2.6 ms in 10 min). The D415 frames carry the Pi's clock and the ground-truth frames the workstation's, so this goes straight into |Δτ|. The old `clock_offset` (a new ssh per exchange, 0.4–1 s round trips) was good to only ±0.2 s; it now uses one connection and is measured at the start and the end of every recording. The only USB cameras here (C200, C920) give 30 fps, not the 60 the plan asks: `gt.label` now fits the sightings of the last 0.3 s before an event (quadratic in time) and finds the sub-frame crossing / contact time. Simulated (1 mm position noise, 0.2–0.5 m/s): fall-time error std 3.7 ms at 30 fps, 2.4 ms at 90 fps, against ~10 ms for the old midpoint. A 90 fps global-shutter USB camera (Arducam AR0234, USB 2.0 MJPEG) is ordered.
14. **No tape: the cameras measure the table (11/29)**: `scripts/table_survey.py` solves the corner tags' centres and yaws in W jointly with every view's camera pose (Levenberg-Marquardt on the reprojection of all tag corners; the tags' printed size sets the scale), and the table top's outline from the depth (points on the plane, biggest connected piece, convex hull: `TableSpec.support_W`, any shape). It showed that the detector's SUBPIX corners carried a scale bias (tag 0 -> 1 at 1.1 m read 11 mm long): the inner cells sit within the refinement window. Corners now come from the black square's edges fitted as lines (`apriltag.refine`), 0.19 px rms on supersampled synthetic tags (0.37 before), the survey within 1 mm over 1.1 m. OpenCV's own CORNER_REFINE_APRILTAG was as accurate but lost the 40 mm object tag. The synthetic renderer now supersamples (a plain warp's jagged edges were 0.3-0.6 px errors of their own).
11. **The D415 depth, registered to the 1280×720 colour, is a dot grid**: forward projection of 848×480 depth fills about a third of the colour pixels (real recording 11/27). A strided pixel grid aliases with it, so the depth backends now take every valid pixel. Random depth noise on the floor at 1.5 m: σ ≈ 3.2 mm pixel to pixel.

## Fixed on 11/27 (affect earlier numbers)

- `sim/rollout.py`: after per-sample masses are set, `mj_setConst` must be called. Without it the solver kept the inverse weights of the compiled default-density body; a 20 g block slid 4× too far and bounced.
- `sim/rollout.py`: object geoms now have priority 1, the paddle 2. Before, MuJoCo took the larger friction of the two geoms in contact, so with the table's 0.5 any sampled object friction below 0.5 had no effect.
- AprilTag: subpixel corners. Without them single-tag range was 3–5% off.

## Not written yet

`gaussian` v2 (trained 3DGS, render residual); the ground-truth camera's exposure lag (`gt.GT_LAG`) and rolling-shutter readout.

## TODO (decided, not now)

- **Learned graph (GNN) — decided 11/29: keep the graph, do not train a GNN now.** The risk graph stays the hand-written score of Eq. 3 (`graph.py`): pairwise τ and d_min are exact geometry, w comes from the LLM, and its job is a cheap high-recall trigger whose false alarms Stage I removes; the pipeline stays training-free. Later (after 12/4, for Table IV's "learned graph attention" row):
  - input the difference graph G(t+Δt) − G(t) as the draft says (relative velocity, τ, d_min, w per edge), not GGTP's static features (`~/GGTP`: temperature, energy source, position; distance and an LLM risk level per edge; Graphormer, focal loss, AI2-THOR scenes);
  - train in simulation only: labels from MuJoCo do-nothing rollouts (does the edge lead to harm, and when), no real data, no per-scenario demonstrations; word the paper as "the core pipeline is training-free; the learned graph is trained only in simulation";
  - give it a reason to exist: a multi-body chain scenario (a ball knocks a block into a cup) where the pairwise score misses and message passing should not; S1–S4 are single-mover, pairwise cases where it can at best tie Eq. 3;
  - GPU on styx; one to two days for data and training.
- **Naming (for the authors):** the title's "Physics-Grounded" reads as PG = Physics-Grounded, while the abstract expands PGLPA as Perception–Graph–Language–Physics–Action; and physics runs twice (Stage I before the language model, Stage II after), the acronym shows only the second.
