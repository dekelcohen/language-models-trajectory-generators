# Fast-RUA - Post-Training a Real-Time Robot-Use Agent

Reference notes for the RobotEra RUA Team's [paper (arXiv:2612.06021v1)](https://arxiv.org/html/2612.06021v1).
See the [Fast-RUA checkout notes](https://github.com/dekelcohen/Fast-RUA/blob/main/docs/models/fast_rua.md)
for the implementation map and the full local run table. Paper results and local runs are
reported separately below.

## Summary (copy-paste block)

```text
* Fast-RUA - Post-Training a Real-Time Robot-Use Agent
  ) Goal: TLDR - train an open-weight VLM to make fast robot decisions locally.
    Let perception tools do 3D geometry; let the model issue short Python calls
    and revise its plan after observing the outcome.
  ) Problem: proprietary robot-use agents are costly and slow; direct RL on
    long reasoning traces is expensive, and reducing reasoning only at test
    time can hurt success.
  ) Tags: VLM, CodeAsPolicy, ActivePerception, RGBD, ClosedLoop, SFT, GRPO, Sim2Real
  ) Project / videos: https://roboterax.github.io/Fast-RUA/
  ) Paper: https://arxiv.org/abs/2612.06021
  ) Code: https://github.com/roboterax/Fast-RUA - Python, Apache-2.0.
  ) Method:
    ) Data Collection: 2,793 successful GPT-6 Astra trajectories, 306 task
      settings and 33,932 decisions across four simulators.
    ) Preprocessing: exclude the evaluator's terminal verdict from the model
      history; retain start views and trim intermediate images as needed.
    ) Training: SFT on concise plans and Python calls in non-thinking mode.
      Mix 50:50 with thinking-enabled VQA targets and normalize token loss per
      source. Then train with GRPO in LIBERO: eight rollouts per task and
      initial state, binary terminal reward, update on mixed-outcome groups.
    ) Inference: Python state persists between turns. The model gets camera
      views, printed results and errors; the host executes requested motion.
    ) Tools: look, find, measure, goto and gripper commands. SAM3 gives masks;
      calibrated depth or RGB-only geometry estimates position and dimensions.
    ) Closed-loop: yes between turns and motion chunks, not continuous VLM control.
  ) Results: LIBERO training reaches 88.76% at update 30 (~10 h, ~650 GPU-hours).
    Held-out RoboLab-120: 20.0% base + harness, 42.1% SFT, 50.8% SFT + RL.
    RoboDojo General Pickup: 45/50 after SFT, including 36/40 unseen layouts.
    Physical FR3: 35/50 vs 9/50 for base + harness across five tasks.
  ) Pro: concise decisions and inspectable Python; the same tool interface
    supports simulation and physical deployment.
  ) Con: calibration and occlusion affect geometry; difficult recovery may
    need longer reasoning. Discrete commands do not replace local feedback.
  ) Models: paper uses Qwen3.8-27B; the later Qwen4-35B-A3B-SFT checkpoint
    is not behind the reported results.
```

## 1. How it differs from AMP1

[AMP1](ml_amp.md) keeps the model weights fixed and provides a Python SDK;
AMP1+ optionally retains code and notes across episodes. Fast-RUA instead
post-trains the model to use short sensing and motion calls. Both update
decisions from observations between motion chunks; neither makes the VLM a
high-frequency controller.

The harness improves the untrained backbone before SFT. In the paper's
ablation, direct RL with the harness reaches 45.0% on RoboLab versus 50.8% for
SFT followed by RL. Penalizing long responses shortens them but slows training.

## 2. How to read the results

- **88.76% is a LIBERO training-curve point**, not held-out test accuracy. The
  estimated RL compute comparison against PEAR does not include teacher traces
  or SFT.
- **Sub-second latency is per completed tool call** in the paper's setup, not
  task time. The controller still has to execute the requested motion.
- **Real FR3:** The 70% score covers five tasks, ten trials each. Whiteboard
  writing and Tower of Hanoi are separate qualitative demos. The released
  `27B-Real` checkpoint uses additional FR3-aligned simulation tasks, not
  physical robot training data.

## 3. Local A100 check and takeaways

In five paired LIBERO tasks at seed 0, both `Fast-RUA-27B-RL` and
`Fast-RUA-Qwen4-35B-A3B-SFT` passed 4/5. Both rotated the stove knob; neither
completed mug placement and microwave closure within 520 steps. No runtime
error was recorded in either microwave run. These are small rollout checks,
not reproductions of the training curve or latency result.

For this repo, expose measurements and their sensor assumptions to generated
code, use fresh observations after meaningful motions, and verify the result
before advancing. Keep evaluator outcomes and privileged simulator state out
of policy inputs, and keep the controller responsible for motion limits.
