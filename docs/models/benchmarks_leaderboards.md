# Robotics Benchmark and Leaderboard Reference

> Checked 2026-12-03. Links describe the benchmark's own project, simulator, and robots—not a
> universal VLA ranking. Scores are comparable only when model, embodiment, data split, observation
> space, randomization, and evaluation protocol match.

## TL;DR

| Benchmark / project | Main purpose | Leaderboard | Simulator | Principal robots / embodiments |
|---|---|---|---|---|
| [LIBERO](#libero) | Lifelong and multitask language-conditioned manipulation | No official live board found | robosuite 1.4 / MuJoCo | Single-arm tabletop manipulation, benchmarked with a Franka Panda-style arm |
| [LIBERO-Plus](#libero-plus) | Robustness of VLA policies under seven perturbation axes | [README leaderboard](https://github.com/sylvestf/LIBERO-plus#libero-plus-benchmark-leaderboard) | Same as LIBERO | Same as LIBERO |
| [robosuite](#robosuite) | Extensible robot-learning simulation framework and task suite | No canonical SOTA board | MuJoCo | 10 built-in arms / mobile / humanoid robots plus additional model packages |
| [RLBench](#rlbench) | Vision-guided manipulation, few-shot, multi-task, imitation and RL research | No official board found | CoppeliaSim through PyRep | Panda is the required benchmark arm; other examples include Sawyer, Jaco, Mico, and UR5 |
| [unitree_rl_gym](#unitree_rl_gym) | Locomotion-policy training and sim-to-real transfer | Not a benchmark or leaderboard | Isaac Gym training; MuJoCo sim-to-sim | Unitree Go2, G1, H1, H1_2 |
| [ManiSkill](#maniskill) | GPU-parallel manipulation simulation, training, and evaluation | No central board found | SAPIEN | Broad single-arm, mobile-manipulation, hand, quadruped, and humanoid support |
| [CALVIN](#calvin) | Long-horizon, language-conditioned tabletop manipulation | [CALVIN leaderboard](http://calvin.cs.uni-freiburg.de/) | PyBullet-based simulation with Tacto tactile sensing | 7-joint Panda-style tabletop arm and parallel gripper |
| [ClevrSkills](#clevrskills) | Compositional visual-language reasoning and manipulation | No central board found | ManiSkill2 / SAPIEN | UFACTORY xArm 6 and Panda, both with vacuum grippers |
| [MolmoSpaces](#molmospaces) | Large-scale open scenes, tasks, assets, and manipulation/navigation evaluation | [MolmoSpaces leaderboard](https://molmospaces.allen.ai/leaderboard) | MuJoCo benchmark runner; assets also support Isaac and ManiSkill workflows | Franka/DROID evaluation; Unitree G1 whole-body support |

### Choosing among them

- **VLA manipulation on a common benchmark:** start with **LIBERO**, **LIBERO-Plus**, or **CALVIN**.
- **Robustness and perturbation testing:** use **LIBERO-Plus** rather than treating original LIBERO
  success as evidence of robustness.
- **Custom tabletop tasks and robot/controller composition:** use **robosuite** or **ManiSkill**.
- **Few-shot, vision-guided manipulation:** use **RLBench**, but pin a protocol because there is no
  maintained canonical board.
- **Compositional reasoning and procedural language:** use **ClevrSkills**.
- **Open household scenes and generated assets:** use **MolmoSpaces**.
- **Legged locomotion, not manipulation:** use **unitree_rl_gym**.

## Benchmark details

## LIBERO

**TL;DR:** A lifelong-learning benchmark for transferring knowledge across language-conditioned
tabletop manipulation tasks. It is the de facto VLA comparison suite, but it is increasingly
saturated on the original clean evaluation.

- **Tasks:** 130 tasks arranged into four suites:
  - **LIBERO-Spatial:** the same goal under varying spatial configurations.
  - **LIBERO-Object:** manipulation of different object instances and categories.
  - **LIBERO-Goal:** different goals in otherwise related environments.
  - **LIBERO-100:** broad lifelong learning; **LIBERO-90** is the pretraining split and
    **LIBERO-10** is the downstream/test split.
- **Task examples:** pick and place, move objects between containers, operate drawers/doors, and
  rearrange tabletop objects according to natural-language instructions.
- **Metrics:** sparse binary task success on a fixed evaluation protocol. The original benchmark is
  commonly reported as per-suite success and four-suite average.
- **Simulator:** LIBERO pins `robosuite==1.4.0`; robosuite 1.4 uses MuJoCo.
- **Embodiments:** fixed-base, single-arm tabletop manipulation. Common evaluations use a 7-axis
  Panda-style end-effector controller and parallel gripper; the project centers task transfer rather
  than cross-embodiment evaluation.
- **Leaderboard status:** no official LIBERO-hosted live leaderboard was found. Paper tables are
  common, but training data and task subsets must be checked. LIBERO-Plus contains a third-party
  table for original LIBERO results.
- **Best use here:** policy baselines and language-conditioned manipulation, not robustness claims
  by themselves.
- **Links:** [project site](https://libero-project.github.io) ·
  [repository](https://github.com/Lifelong-Robot-Learning/LIBERO) ·
  [paper](https://arxiv.org/abs/2306.03310)

## LIBERO-Plus

**TL;DR:** A stress test for whether LIBERO performance is actually robust or mostly relies on
visual, spatial, and embodiment shortcuts.

- **Tasks:** 10,030 task variants derived from LIBERO. It perturbs seven dimensions:
  1. camera viewpoint
  2. robot initial state
  3. language instruction
  4. lighting
  5. background texture
  6. sensor noise
  7. object layout
- **Protocol:** intended as a drop-in replacement for LIBERO, with the perturbation category and
  difficulty supplied by `task_classification.json`. Its documented evaluation changes the default
  from 50 trials per task to one trial per task; verify the selected subset and seed.
- **Metrics:** success on each perturbation axis plus a total/aggregate score. Reporting only the
  aggregate hides the very large camera and initial-state sensitivity.
- **Simulator / embodiments:** the LIBERO/robosuite/MuJoCo stack and the same single-arm tabletop
  setup.
- **Leaderboard:** the project maintains a static
  [README leaderboard](https://github.com/sylvestf/LIBERO-plus#libero-plus-benchmark-leaderboard)
  and accepts additions by pull request. It is not a hosted challenge service.
- **Caveat:** a high original-LIBERO score is not equivalent to LIBERO-Plus robustness; papers report
  large drops under modest viewpoint and initial-state changes.
- **Links:** [repository](https://github.com/sylvestf/LIBERO-plus) ·
  [project page](https://sylvestf.github.io/LIBERO-plus) ·
  [paper](https://arxiv.org/abs/2510.13626) ·
  [assets](https://huggingface.co/datasets/Sylvest/LIBERO-plus)

## robosuite

**TL;DR:** The common simulation framework underneath LIBERO and RoboCasa. Treat it as an
environment and robotics API, not as one fixed benchmark.

- **Tasks:** standardized manipulation environments such as pick/place, stacking, assembly,
  lifting, wiping, nut/peg tasks, door interaction, and multi-arm operation. Users can compose new
  environments from robots, grippers, mounts, objects, arenas, and controllers.
- **Simulator:** MuJoCo, using the Python MuJoCo binding in current versions.
- **Controllers:** joint velocity, inverse kinematics, operational-space control, and whole-body
  control.
- **Embodiments:**
  - **Arms:** Panda, Sawyer, IIWA, Jaco, Kinova3, UR5e, Baxter.
  - **Humanoid / mobile:** GR1, Spot, TIAGo.
  - **GR1 variants:** fixed lower body, floating body, and arms-only; humanoid support includes
    Inspire hands.
  - **Bases:** Rethink mounts, Omron mobile base, and Spot base.
  - **Grippers:** Panda, Rethink, Robotiq 85/140, Robotiq 3-finger, Jaco 3-finger, Inspire, BD, and
    wiping grippers.
- **Extensibility:** arm, gripper, and base are composable. `robosuite_models` adds another robot
  model collection, so a task's exact URDF and controller still need to be recorded.
- **Leaderboard status:** no canonical robosuite-wide SOTA board. Its dependent benchmarks
  (LIBERO, RoboCasa, and others) define their own evaluation protocols.
- **Links:** [project](https://robosuite.ai) ·
  [documentation](https://robosuite.ai/docs/overview.html) ·
  [robot reference](https://robosuite.ai/docs/modules/robots.html) ·
  [repository](https://github.com/ARISE-Initiative/robosuite) ·
  [paper](https://arxiv.org/abs/2009.12293)

## RLBench

**TL;DR:** A large CoppeliaSim task collection emphasizing visual observations, multi-task learning,
imitation, reinforcement learning, and few-shot transfer.

- **Tasks:** vision-guided manipulation task definitions under `rlbench/tasks`, including reaching,
  picking, placing, stacking, pushing, opening/closing, insertion-like actions, and tool/object
  interactions. The repository is intentionally task-programmatic, so inspect a concrete task
  set/version rather than quoting a single task count.
- **Few-shot protocol:** the project provides task-set splits with 10, 25, 50, or 95 training tasks
  plus five test tasks (for example `FS10_V1`).
- **Metrics:** task success; papers often add few-shot transfer or performance versus demonstration
  count. Results are not normalized across custom task subsets.
- **Simulator:** CoppeliaSim v4.1.0 through PyRep.
- **Embodiments:** Franka Panda is the required comparison arm. The repository historically exposes
  support/examples for Mico, Jaco, Sawyer, and UR5, but benchmark-model comparisons should remain
  on Panda.
- **Observations:** task code can expose RGB, depth, segmentation/mask, point cloud, and
  low-dimensional state. Vision-based protocols should explicitly reject privileged state if that
  is part of the claim.
- **Leaderboard status:** no official current leaderboard found. Use the exact task split, frame
  rate, action space, and episode count from each paper.
- **Links:** [project site and paper](https://sites.google.com/view/rlbench) ·
  [repository](https://github.com/stepjam/RLBench)

## unitree_rl_gym

**TL;DR:** A training-to-deployment framework for Unitree locomotion. It is useful for comparing
sim-to-real workflows, but it is not a manipulation benchmark and has no SOTA board.

- **Tasks:** velocity/locomotion control for `go2`, `g1`, `h1`, and `h1_2`; behavior is defined by
  rewards, terrains, commands, and curriculum in the RL environment.
- **Simulator and pipeline:** NVIDIA Isaac Gym for parallel training, MuJoCo for sim-to-sim transfer,
  and Unitree deployment tooling for sim-to-real.
- **Robots:** Unitree Go2 quadruped, and G1, H1, H1_2 humanoids.
- **Metrics:** reward, tracking of commanded velocity/pose, survival, and real-robot behavior are
  framework-specific. No benchmark-wide scalar is defined.
- **Leaderboard status:** none; it is infrastructure built on `legged_gym` and `rsl_rl`.
- **Links:** [repository](https://github.com/unitreerobotics/unitree_rl_gym)

## ManiSkill

**TL;DR:** A GPU-parallel SAPIEN framework for training and evaluating manipulation policies at high
throughput, with many built-in and external robot tasks.

- **Task families:** tabletop two-finger-gripper manipulation, dexterous-hand tasks, humanoid and
  quadruped control, mobile manipulation, digital-twin tasks, drawing/control tasks, and external
  benchmark integrations. Soft-body simulation is not part of the current ManiSkill3 task set.
- **Simulator:** SAPIEN, with GPU-parallel physics and rendering. GPU simulation is Linux/NVIDIA
  oriented.
- **Built-in tools:** vectorized parallel environments, baselines and integrations for RL, imitation
  learning, diffusion policies, and VLA experiments.
- **Embodiments:** the ManiSkill3 robot catalog includes:
  - Panda, floating Panda, Panda with wrist camera or tool, Panda-compatible floating hands.
  - Google Robot, Fetch, UR10e, WidowX 250S / AI, SO100, Koch v1.1, TriFinger Pro.
  - Allegro and Inspire hands; D'Claw; dexterous floating-hand variants.
  - Unitree G1, H1, Go2, plus simplified G1/H1 variants.
  - ANYmal C, Stompy, MuJoCo Humanoid, and additional experimental/community robots.
- **Caveat:** catalog support does not mean every robot has a task or validated dataset. Check the
  task's registered robot and action space.
- **Leaderboard status:** no central ManiSkill-wide SOTA board found. Evaluate a concrete
  benchmark/task set and report simulation version, demonstrations, observation space, seeds, and
  episodes.
- **Links:** [repository](https://github.com/haosulab/ManiSkill) ·
  [documentation](https://maniskill.readthedocs.io/) ·
  [task index](https://maniskill.readthedocs.io/en/latest/tasks/index.html) ·
  [robot catalog](https://maniskill.readthedocs.io/en/latest/robots/index.html) ·
  [ManiSkill3 paper](https://arxiv.org/abs/2410.00425)

## CALVIN

**TL;DR:** The main long-horizon, language-conditioned manipulation benchmark for evaluating
whether a policy can complete chains of instructions while scenes remain dynamically changed.

- **Tasks:** procedural chains of tabletop instructions in four visually distinct environments
  (A–D). Tasks include manipulating drawers, blocks, sliders, lights, and objects through long
  multi-step instruction sequences.
- **Primary protocol:** long-horizon multi-task language conditioning (**LH-MTLC**). The agent
  receives a language sequence, and success is measured at each point in the chain plus average
  completed chain length. Common domain-generalization splits include D→D, ABC→D, and ABCD→D.
- **Data:** approximately 6 hours of teleoperated play per environment; the public downloads expose
  D, ABC, and ABCD training sets plus a small debug set.
- **Observations:** static and gripper RGB-D, tactile images, and proprioception. Policies are often
  compared using differing subsets, so the observation modalities are essential to the table.
- **Action space:** absolute or relative end-effector control plus binary gripper action; joint
  control is also represented in the package.
- **Simulator:** PyBullet-based CALVIN environments with Tacto tactile simulation in the standard
  installation path.
- **Embodiment:** a fixed-base, 7-joint Panda-style tabletop arm with a parallel gripper. CALVIN is
  not a cross-embodiment benchmark.
- **Leaderboard:** the authors maintain the
  [CALVIN leaderboard](http://calvin.cs.uni-freiburg.de/). Read the train/test split and modality
  columns; MTLC and average-length rows are different metrics.
- **Links:** [repository](https://github.com/mees/calvin) ·
  [paper](https://arxiv.org/abs/2112.03227)

## ClevrSkills

**TL;DR:** A procedurally generated suite for compositional language and visual reasoning, designed
to expose whether policies transfer object relations and multi-step constraints rather than memorize
individual demonstrations.

- **Tasks:** 33 tasks at three compositional levels:
  - **L0:** 12 foundational tasks.
  - **L1:** 15 tasks composing spatial, relational, and object-level concepts.
  - **L2:** 6 longer or more strongly composed tasks.
- **Examples:** matching poses and moving objects without collisions, alongside generated relation
  and manipulation tasks.
- **Data:** roughly 330k oracle trajectories.
- **Simulator:** ManiSkill2, backed by SAPIEN. The main project records v0.5.3 as the matching
  ManiSkill2 generation.
- **Embodiments:** UFACTORY xArm 6 and Franka Panda, each configured with a vacuum gripper.
- **Evaluation:** the separate `clevrskills-bench` repository provides the StreamRoboLM baseline,
  checkpoints for L0/L1/L2, and commands to evaluate the held-out `test` split. Reproducibility of
  the paper uses the ClevrSkills `v0` branch.
- **Metrics / leaderboard:** no project leaderboard was found. The evaluation configuration and task
  level are authoritative; report held-out task level and per-task success rather than combining
  unlike papers implicitly.
- **Links:** [repository](https://github.com/Qualcomm-AI-research/ClevrSkills) ·
  [evaluation repository](https://github.com/Qualcomm-AI-research/clevrskills-bench) ·
  [paper](https://arxiv.org/abs/2411.09052)

## MolmoSpaces

**TL;DR:** A large open asset/scene ecosystem and reproducible benchmark runner for manipulation and
eventually navigation. It emphasizes self-contained scenes and object/task configurations that can
be shared across simulators.

- **Task families:** `MS-*` MolmoSpaces tasks and `MB-*` MolmoBot tasks. The documented task
  configurations cover:
  - close/open articulated containers
  - pick
  - pick-and-place, including next-to and color-conditioned variants
  - randomized cameras, backgrounds, and procedural scene/object placement
- **Benchmark format:** each `benchmark.json` contains self-contained episodes with scene, robot
  pose, object pose, cameras, language instructions, and evaluation condition.
- **Simulator:** MuJoCo is the official benchmark runner. The asset ecosystem is intended to be
  usable in MuJoCo, Isaac, and ManiSkill workflows, but identical physics/vision behavior should
  not be assumed across those imports.
- **Robots:**
  - **Benchmark evaluation:** Franka, including DROID-style visual/control configurations.
  - **Additional supported embodiment:** Unitree G1 with a SONIC-based whole-body controller.
  - G1 installation support is not the same as a public G1 leaderboard result.
- **Metrics:** benchmark-defined success conditions, commonly aggregated per task and episode;
  policy outputs are collected into CSV. Confirm whether `oracle` or another success condition is
  used.
- **Versioning:** the project documentation asks benchmark and leaderboard users to pin the
  documented released version rather than relying on the changing `main` branch.
- **Leaderboard:** [MolmoSpaces leaderboard](https://molmospaces.allen.ai/leaderboard).
- **Links:** [repository](https://github.com/allenai/molmospaces) ·
  [documentation](https://allenai.github.io/molmospaces/) ·
  [paper](https://arxiv.org/abs/2602.11337) ·
  [data and assets](https://huggingface.co/datasets/allenai/molmospaces)

## How to cite a benchmark result

Always record:

1. simulator and version;
2. environment/task suite and exact split;
3. robot/embodiment and controller/action space;
4. allowed training data and demonstrations;
5. observation modalities, especially RGB-only versus depth/state/privileged information;
6. seeds, episode count, and randomization;
7. success/partial-credit metric and aggregation;
8. whether the result is an official leaderboard entry, project README, or paper self-report.

This prevents a common false comparison: a model leading original LIBERO, CALVIN D→D, or a
single-seed custom robosuite task has not thereby beaten a model on LIBERO-Plus, CALVIN ABC→D, or
another official benchmark split.
