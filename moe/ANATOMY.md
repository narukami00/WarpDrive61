# Art selection and figure construction

## Start here

For one new illustration, use a new empty **Work → Build** project. Set Guided to **Always**, enable native vision and visual review, and choose **1 polish pass, 24 minutes and 36 calls**. Ask for one root-level named file, for example `crossing.png` plus editable source or `chase.svg`. Leave uploaded references empty for this experiment. A reference-led edit or an existing project keeps the normal edit workflow.

The optional comparison stage requires at least 15 minutes and 16 tool calls. Planning, model inference, image encoding, voting and rendering share the task clock. Shorter requests can still use the paint engine. Approval, file scope and review-before-apply continue to work normally. Changes stay in the draft until applied.

### What runs locally

1. Qwen designs two small color compositions with different staging. Each is a data-only paint score. The renderer accepts complete marks, records omitted malformed study lines and retries an invalid study once. It falls back to ordinary planning if there are fewer than two usable studies.
2. Qwen sees the two real PNGs without author or pass labels. It votes twice in separate requests with reversed A/B order. Only two votes for the challenger replace the first candidate. A tie or missing ballot leaves the first in place. The two calls use the same model and can share biases.
3. The winning study goes to the director and Pi. For supported poses the harness also transfers the model's own landmarks, scaled uniformly to the target frame. Qwen controls composition, pose, colors, scene and edits. Local geometry code draws the articulated body. The resulting anatomy is partly procedural.
4. Chrome or the paint engine renders the full-size draft. A separate context inspects it, including joint overlays when available. Its observations are suggestions. Pi can choose to leave the picture alone or make a revision.
5. The original and a changed, valid revision are shown to the judge in both orders. The winner stays in the working draft. Multi-file changes, cancellation or a concurrently changed draft can prevent safe replacement. The selection record and snapshots let you inspect what happened.

The Work message has a collapsible **Art selection** summary. Expand it for both votes, with A and B mapped back to file versions. Session-local evidence lives in `target/workbench/sessions/<session>/art-trials/<run>/`. The original and revision files are archived outside the draft so users can retrieve the other option. This is local working data and can contain private art and prompts. Reusing a project for an edit does not automatically repeat the tournament.

## Anatomy

### Why structure first

- [HumanSD](https://arxiv.org/abs/2304.04269) and [Stable-Pose](https://arxiv.org/abs/2406.02485) study pose-conditioned image synthesis. Stable-Pose highlights difficult viewing angles. The transferable idea here is to represent pose explicitly and preserve it through refinement. These papers did not test our Qwen pipeline.
- In [Drawing the Mannequin](https://www.proko.com/course-lesson/drawing-the-mannequin), a simplified figure connects gesture to the final anatomy. Pi represents a rib-cage axis, pelvis, limb chains and contacts before surface decoration. [This Princeton drawing chapter](https://assets.press.princeton.edu/chapters/s9496.pdf) illustrates comparing proportions in head units. Our numerical defaults are adjustable drawing conventions, not population measurements.
- [FABRIK and its extensions](https://andreasaristidou.com/FABRIK) discuss joint constraints and unreachable targets. Our 2D solver uses a closed-form two-link construction. Each limb gets an origin, a contact and a preferred bend direction. Unreachable contacts can stretch the projection and trigger a warning. This is not a 3D biomechanical solver.
- [HandRefiner](https://arxiv.org/abs/2311.17957) and [HumanRefiner](https://arxiv.org/abs/2407.06937) motivate checking and revising local structures. We render hands with individual digits, expose grip controls and inspect actor crops alongside the complete scene. No diffusion model runs.
- [AP-10K](https://arxiv.org/abs/2108.12617) distinguishes families and species in animal pose evaluation. The [University of Minnesota veterinary anatomy material](https://vanat.ahc.umn.edu/run/) discusses differences between front and rear limbs. Our canine profile uses separate forelimb and hindlimb bends with a raised heel. Other animals retain freehand drawing. The library does not treat every quadruped as a dog.

### Commands

Ordinary users need only describe the scene. These commands are for the model, developers and manual editing. All coordinates are screen pixels, origin at top left, positive Y downward. Replace the palette names with six-digit hex colors. Facing can be left or right.

```text
person right shoulderX shoulderY pelvisX pelvisY farHandX farHandY nearHandX nearHandY farSoleX farSoleY nearSoleX nearSoleY #skin #hair #shirt #pants
hound left chestX chestY rumpX rumpY noseX noseY farFrontPawX farFrontPawY nearFrontPawX nearFrontPawY farBackPawX farBackPawY nearBackPawX nearBackPawY tailTipX tailTipY #coat #cream #dark
```

For a person, optionally append two gesture words, far hand first. Each is `open`, `point` or `grip`. Far and near mean behind and in front of the torso. They do not specify anatomical left and right. A projected hand position marks the palm. The sole is a ground contact. A raised foot may intentionally be in midair.

In a `.paint.txt` file the command is one mark in drawing order. The renderer composites it onto the current layer and applies the same clipping, texture and blur as other marks. In SVG, put the command inside `<!--pose COMMAND-->` on one line at the intended drawing position. Pi expands the comment into a local use element with editable vector definitions at the end of the file. The result has no runtime dependency. Edit the source comment to re-pose. Deliberate changes inside generated definitions prevent automatic re-expansion so that custom edits are not silently lost.

### What the checks establish

The left image in a joint sheet is the actual rendered crop. The right image adds the planned joints, with gold for near and blue for far. Chrome reports the transform of each generated use element. The overlay respects viewBox scale and group transforms. Occluding clothing, objects or frame boundaries can conceal a perfectly connected skeleton. The overlay represents intended geometry. For static SVG and paint scores the checker also renders a second view with articulated bodies hidden. At each projected joint it records the fraction of nearby pixels that change by 12 or more in any RGB channel. A fraction below 6% triggers an advisory. This test can miss occlusion by another figure or flag an intentionally covered wrist. It skips animated SVGs. The rendered views stay separate from the working file.

When the two versions have compatible registered figures and at least 160 seconds remain, both voters also see paired close-ups of the actual pixels around palms or muzzle and paw. The crops follow the same actor and share the same scale across versions. No skeleton or warning labels are given to the voter. The gallery keeps both close-ups and both landmark sheets.

[PoPArt](https://arxiv.org/abs/2301.05124) includes annotated people in multiple artistic styles. [BLINK](https://arxiv.org/abs/2404.12390) motivates testing fine visual judgments directly. A model's description alone is insufficient evidence. We inspect the rendered silhouette, attachment, limb count, intended reach, weight, contact, grip, occlusion and consistency at normal display size. A second vote in reversed order is a check on [position bias](https://arxiv.org/abs/2406.07791), not independent ground truth.

The optional [OpenCV Zoo MediaPipe landmark model](https://github.com/opencv/opencv_zoo/tree/main/models/pose_estimation_mediapipe) runs on CPU through ONNX Runtime. It is enabled only for registered person crops when a hash-checked local file is available at `target/pose-eval/pose_estimation_mediapipe_2023mar.onnx`. See [Google's pose landmark overview](https://developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker) for the landmark convention. No network call occurs at inference. Without the file or dependencies, geometry, rendering and native visual review remain available.

We compare matched shoulders, elbows, wrists, hips, knees and ankles under both side assignments. We require six visible points and report disagreements over 15% of the larger crop dimension. This heuristic is advisory. A quick local control on a stylized canine returned very high human confidence. Confidence cannot establish species, missing anatomy or quality. The CPU result never decides a ballot.

### Test protocol

The paired cases in [competitive_art.py](research/harness_bench/competitive_art.py) and [figure_trials.py](research/harness_bench/figure_trials.py) use identical prompts, model settings and hard limits for market and dive. New briefs separately exercise a leaping canid and a human balancing on one foot. Use an idle local server. Keep all failed, stopped and fallback runs. In each fresh session the local model alone designs and edits the scene.

```powershell
python research/harness_bench/competitive_art.py 8787 target/comparison/first
python research/harness_bench/figure_trials.py 8787 target/comparison/revised
python research/harness_bench/art_gallery.py target/comparison
python research/harness_bench/check_art_gallery.py target/comparison
```

Open `target/comparison/gallery.html`. The viewer uses the saved assets directly. Judge the composition and character separately. For the market, check both bodies and the exchange at the stall. For the chase, check all four limb chains, tail continuity, jaw contact, timing and overlap. For the runner, trace both arms and legs and check pole grip and foot support. For the dive, count visible appendages without assuming that hidden limbs are absent, and follow the cable and grasp. Record effects of the study vote separately from the final vote. Multiple system components change in the revised arm, so this is an exploratory trial.

