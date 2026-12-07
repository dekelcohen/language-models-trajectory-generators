# AMP1 - On Agentic Manipulation Policies

Reference notes for Apple's [paper (arXiv:2611.09892v1)](https://arxiv.org/html/2611.09892v1)
and the sibling checkout `E:\Robotics\VLM_Robotics\ml-amp` at `d59353a`. Paper results are
author-reported; code paths below are relative to that checkout. Local Bedrock and recording
extensions are not part of the paper's evaluation protocol.

---

## Summary (copy-paste block)

```text
* AMP1 - On Agentic Manipulation Policies
  ) Goal: TLDR - give a fixed frontier VLM a persistent Python interpreter and a robot SDK
    --> let it request camera views and proprioception, compute geometry, and write timed
    TCP trajectories --> a host controller checks and executes motion --> the same model
    sees new evidence and changes strategy. AMP1+ optionally retains notes and code across
    episodes without changing model weights.
  ) Problem: learned robot policies depend on demonstrations, skill orchestration inherits
    the limits of its skill library, and offline program synthesis cannot revise the
    strategy at deployment. Can a generalist model stay in the loop and control motion?
  ) Tags: ZeroShot, FewShot, ContinualLearning, VLM, CodeAsPolicy, ActivePerception,
    RGBD, ClosedLoop, MotionPreview, Bimanual, MobileManipulation, Sim2Real
  ) Project / videos: https://apple-aiml-research.github.io/ml-amp/
  ) Paper: https://arxiv.org/abs/2611.09892
  ) Code: https://github.com/apple-aiml-research/ml-amp - Python, Apple Software License.
  ) Method:
    ) Data Collection: no task demonstrations or practice for zero-shot evaluation.
      AMP1+ practices on its own RoboDojo layouts; a debrief sees rollouts and binary grades.
    ) Data Augmentation: no training set to augment; benchmark perturbations and held-out
      layouts are part of the evaluation design.
    ) Preprocessing: on-demand RGB, depth, camera calibration and proprioception; calibrated
      depth is fused into colored point clouds and optionally segmented and tracked as an
      editable scene model. The model can display its own crops, overlays and renders.
    ) Training / Regularization: none for the manipulation harness. AMP1+ changes a file
      workspace, not model parameters.
    ) Inference: Python cells can combine observation, computation and robot SDK calls.
      The host densifies timed TCP waypoints, solves IK and validates the resulting motion.
      Each model turn can react to printed output, exceptions and selected images.
    ) Tools: python, view_image, finish_episode, submit_report; SDK calls for sensing,
      editable perception, FK/IK, motion preview and execution, and optional collision
      queries. The assistive ablation adds pick/place routines; basic has none.
    ) Closed-loop: yes between model turns and motion chunks; the evaluated VLM does not
      continuously revise a trajectory in flight. A model's report is not the benchmark grade.
    ) Lower-level models: no learned action head in AMP1 basic; S2M2 stereo estimates real
      robot depth. The text-only ablation uses a separate model instance to describe images.
  ) Results: RoboLab-120 default 85.6% Gemini 4 Argon / 82.8% Opus 5.5 vs 49.2% VLA /
    42.9% WAM leaderboard entries. Gemini: LIBERO-PRO 95.2%, robosuite 100% (700/700),
    BEHAVIOR-1K 96% (48/50). Real Franka FR3, Opus 5.5: 104/108 with controller
    recovery, 94/108 without. RoboDojo: 26.4% zero-shot, 84.1% after selected per-task
    practice on different layouts, 57.6% after one continual pass across 42 tasks.
  ) Pro: one SDK supports multiple embodiments; the model can actively gather evidence,
    revise a failed approach and invent manipulation procedures instead of picking skills.
  ) Pro: fixed weights and inspectable Python, tool results and images; successful code
    can be reused within an episode or explicitly retained in AMP1+.
  ) Con: slow API loop, approximate geometry and calibration, and no continuous VLM
    correction within a running chunk. Basic preview is not a full scene-collision check.
  ) Dataset / assets: third-party RoboLab-120, CaP-Gym and RoboDojo benchmarks, locked
    dependencies and released RoboDojo notebooks; no AMP-trained weights.
  ) Models: paper compares 13 generalist models and reasoning settings; headline sim
    results use Gemini 4 Argon, real robot and main memory study use Claude Opus 5.5.
  ) Hardware / simulator: real FR3 + Robotiq 2F-85 + three ZED views; simulated Panda,
    dual ARX X5 and mobile Galaxea R1Pro in Isaac Sim, MuJoCo or OmniGibson by suite.
```

---

## 1. TL;DR

AMP1 is a **model-in-the-loop robot controller**, not a trained policy checkpoint. The model
chooses what to look at, writes Python to measure the scene and generate motion, then observes
what actually happened before continuing. In contrast to [GPT-Policy](gpt_policy.md), the model
does not receive a compiled demonstration plus a fixed observation at each decision, and it is not
limited to one structured Cartesian command: a Python cell can compose multiple sensing,
computation and SDK calls. The executable interface is the contribution; the frontier model is
replaceable. AMP1+ adds a way to reuse code and notes across episodes rather than relearning
them on every reset.

## 2. Paper at a glance

| Evaluation | Reported result | Protocol / comparison |
|---|---|---|
| RoboLab-120 (Fig. 2B) | Gemini 4 Argon: 85.6% default, 84.0% vague, 87.1% specific. Opus 5.5: 82.8%, 79.8%, 82.8% | 1,200 episodes per instruction variant; default comparison: 49.2% leading VLA, 42.9% leading WAM. The repeats start from the same scene per task, so instruction robustness is not layout generalization. |
| CaP-Gym LIBERO-PRO (Fig. 2C) | 95.2% with Gemini 4 Argon | 3,000 episodes with object or instruction perturbations. CaP-Agent0: 18.2% zero-shot; practiced HarnessPAI: 96.5%. |
| CaP-Gym robosuite (Fig. 2D) | 700/700 with Gemini 4 Argon | Seven tasks, two bimanual, 100 episodes per task. |
| CaP-Gym BEHAVIOR-1K (Fig. 2E) | 48/50 with Gemini 4 Argon | Two mobile manipulation tasks; zero-shot CaP-Agent0: 64%. |
| Real robot (Table 1, Table S1) | 104/108 (96.3%) with Opus 5.5 and controller recovery; 94/108 (87.0%) without | 12 tasks, three FR3 instances, three trials each per instance. FLUX 3 Action: 49/108; pi0.5: 30/108. Baselines terminate on controller errors. Successful AMP1 runs average 280 s: 69 s execution, 211 s reasoning. |
| RoboDojo (Fig. 4) | 26.4% zero-shot; 84.1% few-shot; 57.6% continual | 42 bimanual tasks, RGB without depth or camera calibration. Reported on held-out layouts; benchmark-provided task recipes and four task-specific notes are available even at zero-shot. |

Two useful controls from Fig. 5: **model choice matters** (82.8% for Opus 5.5, 51.6% for
Haiku 5.5, 35.2% for Opus 4.5 on RoboLab-120), and **more reasoning helped all 13 evaluated
models**. The assistive harness lowered success for the four strongest models by up to 7.5
points but helped the six weakest by up to 17.6 points. The authors attribute part of that
trade-off to assistive retries hiding outcome details the stronger models could act on.

| Opus 5.5, all RoboLab cameras | Success | Mean model calls / episode |
|---|---:|---:|
| RGB + calibration + depth + perception tools | 82.8% | 34.8 |
| RGB + calibration + depth | 81.9% | 38.7 |
| RGB + calibration | 81.1% | 46.3 |
| RGB only | 75.8% | 53.5 |
| Text descriptions instead of RGB | 36.8% | Not reported here |

The paper shows active compensation, not that sensing is free to remove: the model triangulates
correspondences without depth, and in a case study fits wrist-camera calibration from images at
known gripper poses. Haiku 5.5 falls to 10.7% in the RGB-only setting. Other examples include
moving occluders to search, pushing an object to expose a grasp, and using a failed move to
infer unseen geometry. These are reported behaviors, not SDK skills or guarantees.

## 3. Architecture map

| Code | Responsibility |
|---|---|
| `src/amp/cli.py`, `src/amp/eval/` | CLI, benchmark scheduling, simulator workers, resume, grading and artifacts |
| `src/amp/agents/loop.py` (`Agent`), `src/amp/agents/tools.py` (`tools_for`) | Model/tool loop, execution feedback, episodic termination and report |
| `src/amp/agents/prompt.py` (`system_text`), `src/amp/agents/prompts/amp1.md` | System instructions plus the selected SDK reference |
| `src/amp/kernel/kernel.py` (`Kernel`), `src/amp/kernel/child.py` (`Repl`) | Persistent Python execution and captured output |
| `src/amp/harnesses/_sdk_amp1_basic/robolab_harness/client.py` (`Episode`) | Agent SDK for observation, geometry and motion; shared across supported embodiments despite the package name |
| `src/amp/harnesses/registry.py`, `src/amp/harnesses/amp1_basic/routes.json`, `src/amp/gateway/policy.py` | Harness selection, route permissions and result filtering for ablations |
| `src/amp/robot_server/`, `src/amp/planning/trajectory.py`, `src/amp/geometry/` | Robot server, path generation, IK, validation and collision geometry |
| `src/amp/robots/`, `src/amp/link/` | Benchmark-specific adapters and observation/action transport |
| `src/amp/perception/`, `src/amp/practice/` | Sensor-derived scene model and optional learning from experience |

## 4. Runtime, sensing and context

1. The model starts with the system prompt and SDK reference. Its first Python turn reads
   `ep.observe()` for the task text, embodiment, camera metadata, current TCP
   and joint/gripper state. The prompt tells it to trust the declared robot rather than assume
   a fixed arm, gripper, camera rig or convention.
2. `python` executes against a per-episode namespace with `rh`, `ep`, `np`, `Image` and `show`.
   Imports, fitted geometry and helper functions persist across cells. `Agent.tool_python`
   returns printed output, errors, images and budget information. It can recover from a kernel
   crash, but a restart loses in-memory variables.
3. `ep.rgb`, `ep.depth`, `ep.camera` and `ep.cloud` expose calibrated inputs as available.
   The model chooses what to attach by calling `show` on a camera view, crop, overlay or
   render. `ContextWindow` in `src/amp/agents/context.py` replaces older images with saved
   paths under context pressure; `view_image` can reload one. This is on-demand live visual
   context, not a demonstration-video compiler.
4. The model verifies from fresh observations or changes its plan. `finish_episode` ends the
   run to be scored as it stands; `submit_report` records the model's belief and diagnosis.
   In the public benchmark runner the official result is separate from that belief.

The optional scene model in `src/amp/perception/pipeline.py` and
`src/amp/robot_server/perception_service.py` clusters the fused depth cloud into voxel-connected
objects, uses color to help separate neighboring objects, extrudes observed height maps into
approximate meshes, and tracks IDs across updates. It can merge touching objects, split one object
or fill an occlusion incorrectly. `segment`, `define_object`, `forget_object` and `reperceive`
let the model correct the representation. A rendered mesh or tracked ID is a hypothesis derived
from sensors, not simulator ground truth.

## 5. Motion and feedback

- **Basic:** timed waypoints specify TCP position, orientation and gripper command in the robot
  root frame. `planning/trajectory.py` (`densify`, `waypoint_path`, `plan_chunk`; under
  `src/amp/`) interpolates translation and orientation, with minimum-jerk time scaling by
  default, then solves sequential IK. The host checks tracking residuals and speed limits,
  returning structured rejection reasons and a minimum-duration estimate when relevant. The
  executor streams the accepted absolute joint targets at the control cadence.
- **Collision distinction:** `preview` is not a complete arm-versus-scene check. The released
  basic SDK documents held-object collision checks and separate `check` / `check_batch`
  queries for sampled arm configurations against the perceived scene. Checks rely on
  approximate robot spheres and partial scene geometry; passing them is not a safety guarantee.
- **Embodiments:** `ep.ee(name)` selects an end effector and `preview_both` / `execute_both`
  handle multi-arm motion. A mobile embodiment exposes base and other joint-group commands
  with its own checks. These are lower-level operations, not fixed manipulation recipes.
- **Assistive ablation:** `src/amp/harnesses/_sdk_amp1_assistive/assist/` adds proposals and
  pick/place execution with internal hold checks and retries. The basic route remains available.
- **Real deployment in the paper:** a Franka controller reflex can interrupt motion; the
  paper's real-robot harness can query and request recovery before replanning. The sibling
  checkout documents simulator reproduction; it does not provide the paper's full FR3
  hardware stack. Do not equate paper recovery with an unconditional retry in live use.

## 6. AMP1+ - memory rather than fine-tuning

The workspace is a versioned folder of notes, Python or data. `src/amp/practice/workspace.py`
packages it; `debrief.py` rebuilds a practice conversation and gives the reflecting agent the
official binary grades and episode traces, without robot control. Normal policy episodes get
the selected workspace, not those grades or historical traces. The reported protocols are:

| | Few-shot | Continual |
|---|---|---|
| Scope | One workspace per task | One workspace shared across 42 tasks |
| Practice (seed 0) | Four layouts per round, up to 12 rounds / 48 episodes, debrief after each batch | One pass in random task order, debrief after each task |
| Selection | Five practice runs per task; choose with seed 1 | One chain, checkpoint after tasks 10, 20, 30 and 42 |
| Final evaluation | Frozen workspace, seed 2 | Frozen checkpoint, seed 2 |
| Code | `src/amp/practice/fewshot.py`, `src/amp/practice/fewshot_eval.py` | `src/amp/practice/continual.py` |

The 84.1% point is **best-of-five selected on a separate validation seed**, not a guarantee
from one practice session. Code reuse reduces repeated model calls; the paper reports that 39
of 42 task memories already hold a code library after two rounds. The samples are self-generated
experience, but the training-free label does not mean AMP1+ is zero-shot or blind to evaluation
feedback. Released notebooks and exact commands are indexed in `docs/practice.md` and
`docs/reproducing-the-paper.md` in the AMP repo.

## 7. Reproduction and limits

The public simulation release targets Linux x86_64 with NVIDIA GPUs and Python 3.11 for AMP;
simulator environments are separate. The paper's runs used Debian 13 and H100 80 GB GPUs.
Use `uv sync --frozen`, `uv run amp doctor`, and the benchmark pins in AMP's
`docs/reproducibility.md`. The benchmark entry points are `uv run amp eval robolab`,
`uv run amp eval capgym` and `uv run amp eval robodojo`; rerunning with the same output directory
resumes. Record the AMP revision, benchmark revision, harness, model and reasoning level.
The inspected checkout adds optional Bedrock transport and per-episode rollout bundles:
`result.json`, `model_calls.jsonl`, `tool_calls.jsonl`, images and optional video. These are useful
for diagnosis but are not evidence of a locally reproduced result.

Benchmark verifiers can disagree with visually plausible outcomes; the paper documents such
cases in RoboLab and LIBERO-PRO. Real stereo depth and hand-eye calibration are noisier than
the corresponding simulation observations. Simulation pausing hides model latency from the
control-step budget. The paper's trials are mostly quasi-static; trajectory-level feedback is
not a substitute for fast local sensing and safety on a live robot.

## 8. Reusable takeaways for this repo

- **Close the loop at motion boundaries.** Within a planned subtask, expose fresh head/wrist
  observations and measured TCP/gripper state after meaningful chunks. Return refused motion,
  achieved pose and execution errors as evidence the trajectory generator can act on.
- **Separate geometry from policy.** Give generated code measured points, rays, frame transforms
  and auditable trajectory checks, not fixed presets for one door or drawer. Explicitly flag
  any new stereo, camera-calibration, tracking or force-sensing assumption before adopting it.
- **Keep raw images available.** Crops and projected waypoints can supplement, not replace,
  images. Use bounded context with references to prior frames; ask for new views when a
  contact or occlusion invalidates stale geometry.
- **Keep our Sim2Real boundary stricter than benchmark recipes.** Do not expose evaluator
  outcomes, simulator state, fixture dimensions, true articulation geometry or success rubrics
  to planner, generator, reviewer or persistent memory. Reuse only independently validated
  code and notes derived from pixels, depth, calibration, proprioception and task text.
- **Preserve controller authority.** Use bounded execution, explicit rejection reasons and a
  deterministic stop path. Do not infer safety from a model's completion claim or from one
  clean preview. Validate on perturbed layouts before treating a routine as reusable.

## 9. References

- Project and video gallery: <https://apple-aiml-research.github.io/ml-amp/>
- Paper: <https://arxiv.org/abs/2611.09892> (Figs. 2-6, Tables 1 and S1, Sections 4A-4F).
- Code: <https://github.com/apple-aiml-research/ml-amp>
- Benchmarks: [RoboLab](https://github.com/NVlabs/RoboLab), [CaP-X](https://github.com/capgym/cap-x),
  [RoboDojo](https://github.com/RoboDojo-Benchmark/RoboDojo).
