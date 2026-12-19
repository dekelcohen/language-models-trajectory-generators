# Language Models as Zero-Shot Trajectory Generators

## Teyun Kwon, Norman Di Palo, Edward Johns

[The Robot Learning Lab](https://www.robot-learning.uk/), Department of Computing, Imperial College London

<a href="https://arxiv.org/abs/2310.11604"><img src="https://img.shields.io/badge/arXiv-%23B31B1B?logo=arxiv&logoColor=%23B31B1B&labelColor=gray"></a>
<a href="https://www.robot-learning.uk/language-models-trajectory-generators"><img src="https://img.shields.io/badge/%F0%9F%92%BB-project%20page-blue"></a>
<a href="https://www.youtube.com/watch?v=J6lg0UXieBs"><img src="https://img.shields.io/badge/video-%23FF0000?logo=youtube&logoColor=%23FF0000&labelColor=gray"></a>

<p float="left">
      <img src="./assets/push_can_right_sawyer.png" width="24%" title="push the can towards the right">
      <img src="./assets/place_apple_in_bowl_sawyer.png" width="24%" title="place the apple in the bowl">
      <img src="./assets/shake_mustard_bottle_sawyer.png" width="24%" title="shake the mustard bottle">
      <img src="./assets/drop_ball_into_cup_sawyer.png" width="24%" title="drop the ball into the cup">
</p>
<p float="left">
      <img src="./assets/pick_rightmost_can.png" width="24%" title="pick the rightmost can">
      <img src="./assets/pick_middle_fruit.png" width="24%" title="pick the fruit in the middle">
      <img src="./assets/move_banana_near_pear.png" width="24%" title="move the banana near the pear">
      <img src="./assets/move_lonely_object.png" width="24%" title="move the lonely object to the others">
</p>

In this work, we investigate if an LLM (GPT-4) can directly predict a dense sequence of end-effector poses for manipulation skills, when given access to only object detection and segmentation vision models, and without any in-context examples, motion primitives, external trajectory optimisers, or robotics-specific training data, with only a single task-agnostic prompt.

This repository contains the code for running the full system in the PyBullet simulation environment. Note that all the experiments for the paper were performed in the real world, and the code has been adapted to run out of the box in the simulator, so that the results of the task-agnostic prompt can be seen quickly and easily. Nonetheless, it should be relatively simple to change the code to run the system on your own robot in simulation or in the real world.

More information on PyBullet can be found [here](https://pybullet.org/wordpress/). The GitHub page can be found [here](https://github.com/bulletphysics/bullet3). A useful quickstart guide can be found [here](https://docs.google.com/document/d/10sXEhzFRSnvFcl3XxNGhnD4N2SedqwdAvK3dsihxVUA/edit?usp=sharing).

This repository also contains the [full prompts](https://github.com/kwonathan/language-models-trajectory-generators/tree/main/prompts), the [prompts used for the ablation studies](https://github.com/kwonathan/language-models-trajectory-generators/tree/main/ablations), along with [example LLM outputs](https://github.com/kwonathan/language-models-trajectory-generators/tree/main/outputs) for a selection of the tasks.

## Table of Contents

- [🧑‍💻 Getting Started](#-getting-started)
  - [Quick Installation Guide](#quick-installation-guide)
  - [Step-By-Step Installation Guide](#step-by-step-installation-guide)
  - [Installing ffmpeg](#installing-ffmpeg)
  - [XMem (Optional)](#xmem-optional)
  - [3D Tracking (Optional)](#3d-tracking-optional)
  - [API Keys and Environment Variables](#api-keys-and-environment-variables)
- [🦾 Running the Code](#-running-the-code)
  - [Setting Your OpenAI API Key](#setting-your-openai-api-key)
  - [Starting the Simulator](#starting-the-simulator)
  - [Simulation Environments (`sim_envs/`)](#simulation-environments-sim_envs)
  - [Simulators (PyBullet / Genesis / adding your own)](#simulators-pybullet--genesis--adding-your-own)
  - [Adding Other Robots](#adding-other-robots)
  - [Adding Other Objects](#adding-other-objects)
  - [Adding Other LLMs](#adding-other-llms)
- [🖥 Code Structure](#-code-structure)
- [📚 Citation](#-citation)

## 🧑‍💻 Getting Started

### Quick Installation Guide

The following commands will install everything required to run the full system in the PyBullet simulation environment. If you would like more information on each command, please refer to the [Step-By-Step Installation Guide](#step-by-step-installation-guide).

```
git clone --recurse-submodules https://github.com/kwonathan/language-models-trajectory-generators.git;
cd language-models-trajectory-generators;
pip install -r requirements.txt;
pip install -U git+https://github.com/luca-medeiros/lang-segment-anything.git;
conda install -c conda-forge "ffmpeg>=7";
mkdir -p images/trajectory
```

The XMem steps (`mkdir XMem/saves` + downloading `XMem.pth`) are **optional** — see [XMem (Optional)](#xmem-optional).

**LLM providers live in a separate repo.** The OpenRouter / Bedrock / Azure / Gemini / Copilot CLI clients, the message builder and the LLM cache are in [`llm_providers`](https://github.com/dekelcohen/llm_providers). `setup_env\setup_everytime.bat` looks for the checkout next to `Robotics` (e.g. `D:\NLP\llm_providers`), then under `NLP` on the same drive (e.g. `E:\NLP\llm_providers`). For a different location, set `NLP_HOME` to the checkout's parent directory before running the script. The script adds the checkout to `PYTHONPATH` and prints a red `ERROR` for any missing `PYTHONPATH` repo folder. Without the `.bat` file, use `pip install -e <path>\llm_providers` or add it to `PYTHONPATH` yourself.

```
git clone https://github.com/dekelcohen/llm_providers.git
```

Before running, set the API keys required by the providers you select on the command line — see [API Keys and Environment Variables](#api-keys-and-environment-variables).

### Step-By-Step Installation Guide

First, clone the repository with the `--recurse-submodules` flag to initialise the XMem submodule:
```
git clone --recurse-submodules https://github.com/kwonathan/language-models-trajectory-generators.git
```
XMem is an optional object-tracking based success detector (`--review-provider xmem`). The default success detection in this fork is the VLM reviewer, so the submodule can be skipped (`git clone` without `--recurse-submodules`) if you do not intend to use it.

Once the repository has been cloned, navigate to the project directory:
```
cd language-models-trajectory-generators
```

Next, we need to install the required packages:
```
pip install -r requirements.txt
```

Then, we need to install the LangSAM model:
```
pip install -U git+https://github.com/luca-medeiros/lang-segment-anything.git
```
[LangSAM](https://github.com/luca-medeiros/lang-segment-anything) is a language-conditioned object segmentation model based on [Grounding DINO](https://github.com/IDEA-Research/GroundingDINO) and [Segment Anything](https://github.com/facebookresearch/segment-anything). It will be used to detect and segment objects to obtain bounding boxes and provide object poses to the LLM. Note that this is all performed automatically, and no human intervention is required.

Then, create the `images` and `images/trajectory` directories:
```
mkdir -p images/trajectory
```
The images generated from running the system will be saved in these directories.

### Installing ffmpeg

`ffmpeg` is used to build the per-attempt trajectory video clips that are sent to the VLM reviewer, and to concatenate each new clip onto the full run video without re-encoding. Install version 7.x (latest) from conda-forge:
```
conda install -c conda-forge "ffmpeg>=7"
```
Verify with:
```
ffmpeg -version
```
If `ffmpeg` is missing, the system still works: it falls back to re-encoding the full video with OpenCV, which is significantly slower on long runs.

### XMem (Optional)

XMem is only needed when running with `--review-provider xmem`. The XMem object tracking model obtains the poses of the relevant objects over the duration of the task execution and provides them to the LLM to determine whether the task was completed successfully or not. The default (`--review-provider vlm`) uses the VLM reviewer instead and requires none of the steps below.

To enable XMem, create the `XMem/saves` directory and download the model weights into it:
```
mkdir XMem/saves
wget -P XMem/saves https://github.com/hkchengrex/XMem/releases/download/v1.0/XMem.pth
```

### 3D Tracking (Optional)

`--tracking` tracks the target object (door handle, grasped object) and the gripper in 3D during trajectory execution: 2D point trackers per camera → depth lift → 6-DoF pose + Kalman filter → monitors such as "is the grasped object still in the gripper". Design, measurements and TODOs: [`docs/plans/3d_tracking.md`](docs/plans/3d_tracking.md).

**1. CPU trackers (default, nothing extra to install).** `template` and `klt` use OpenCV from `requirements.txt`:
```
python main.py --tracking --tracker-provider template --tracker3d pose_tracker
```
| Flag | Values | Default |
|---|---|---|
| `--tracking [components]` | bare `--tracking` = config defaults; components pick the 2D tracker and add-ons: `cotracker` (= `remote`), `cotracker-local` (= in-process `cotracker`), any `--tracker-provider` value, `roma` (RoMa v2 re-detection, see 3.). Example: `--tracking cotracker roma` | off |
| `--tracker-provider` | `template`, `klt`, `cotracker` (in-process, CUDA torch), `remote` (CoTracker3 on the GPU server, see 2.), `hybrid` / `hybrid_remote` (CoTracker3 + a KLT bridge between window flushes, experimental, see docs/plans/3d_tracking.md §13.14), `csrt` (needs `opencv-contrib-python`) | `template` |
| `--track-roma` / `--no-track-roma` | RoMa v2 re-detection while the pose is lost (same as the `roma` component) | off |
| `--tracking-server` | `no-shutdown`, `shutdown`, `no-launch` (GPU server lifecycle for `remote`) | `no-shutdown` |
| `--tracker3d` | `depth_fusion`, `pose_tracker` (pose, occlusion modes, re-acquisition, gripper FK), `triangulate`, `rigid_refine` | `depth_fusion` |
| `--track-cameras` | any of `head wrist shoulder` | `head wrist` |
| `--track-camera-fps` / `--track-latency` | simulated camera rate / `measured`, `zero`, a latency profile | `30` / `measured` |

**2. CoTracker3 (optional, GPU recommended).** CoTracker3 (online) is the drift-robust 2D tracker: it carries the door handle through an occlusion, which the CPU trackers cannot (`docs/plans/3d_tracking.md` §13.11-13.12). It needs a CUDA build of torch. The `requirements.txt` torch is CPU-only, and CoTracker is not real time on CPU. There are two ways to run it:

- **in-process** (`--tracker-provider cotracker`): the main env itself has CUDA torch;
- **through the GPU server** (`--tracker-provider remote`, recommended): CoTracker runs in its own env, or on another machine, and the CPU-only main env talks to it over TCP/WebSocket. The server is started automatically on first use (see [`gpu_server/README.md`](gpu_server/README.md)).

*2a. Create the CoTracker env* (`env_lapa_tracking`, the name the auto-launcher looks for):
```
conda create -n env_lapa_tracking python=3.10 -y
conda activate env_lapa_tracking
# CUDA torch. Pick the wheel that matches your driver (nvidia-smi -> "CUDA Version"):
#   driver >= 520 (CUDA 11.8+): pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cu121
#   driver 516-519 (CUDA 11.7, e.g. the RTX A1000 laptop here, driver 517.89): only cu117 works
pip install torch==2.0.1 --index-url https://download.pytorch.org/whl/cu117
pip install "numpy<2" opencv-python-headless einops timm
pip install fastapi uvicorn websockets          # the gpu_server (WS + REST); TCP works without them
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```
- Do not upgrade torch past what the driver supports. cu118/cu121 wheels fail with "driver is too old" on a CUDA 11.7 driver.
- Keep `numpy<2` with torch 2.0.x.
- On a GPU with 4 GB of VRAM, CoTracker3 online uses ~100 MB per camera stream (fp16 autocast).

*2b. Download the model once* (`torch.hub` clones `facebookresearch/co-tracker` and fetches the checkpoint into `TORCH_HOME`). Later runs work offline:
```
<env_lapa_tracking>\python.exe -c "import torch; torch.hub.load('facebookresearch/co-tracker', 'cotracker3_online')"
```
With `TORCH_HOME` unset, this goes to torch's user cache `%USERPROFILE%\.cache\torch`. That is also the default the tracker and the server use, and it is kept outside the repo so the hub source code does not show up in repo searches. Set `TORCH_HOME` only if you want a different location.

*2c. Run.* The remote provider is the recommended way:
```
# remote (main env stays CPU-only). The first run starts the server in env_lapa_tracking and leaves it running:
python main.py --tracking --tracker-provider remote --tracker3d pose_tracker
#   --tracking-server no-shutdown (default) | shutdown (stop it at exit) | no-launch (never start one)
# in-process (only if the main env has CUDA torch):
python main.py --tracking --tracker-provider cotracker --tracker3d pose_tracker
```
- The auto-launcher picks the server's interpreter from `$GPU_SERVER_PYTHON`, then `config.gpu_server_python`, then the conda env `config.gpu_server_conda_env` (`env_lapa_tracking`). If none exists, the current env is used only when it has CUDA torch itself (one env for everything); otherwise the run stops at startup with an error pointing here instead of falling back to a CPU-only env.
- The server log is `outputs/gpu_server/server_<port>.log`. A launched server exits after 30 min with no requests.
- To use a server on another machine, set `GPU_SERVER_URL=ws://<host>:8765/v1/ws`, plus `GPU_SERVER_TOKEN` (required for non-loopback binds). Over slow links, also set `GPU_SERVER_CODEC=jpeg` (14.5 KB per frame instead of 192 KB, same accuracy).
- **No local GPU at all?** Run the server on Kaggle or Colab with [`gpu_server/kaggle_gpu_server.ipynb`](gpu_server/kaggle_gpu_server.ipynb). It publishes a `wss://….trycloudflare.com` URL. Set it as `GPU_SERVER_URL` and run with `--tracking-server no-launch`. See [`gpu_server/README.md`](gpu_server/README.md#kaggle--colab-expose-the-server-to-a-cpu-only-client-gpu_serverexposepy).
- Start a server by hand:
  ```
  <env_lapa_tracking>\python.exe -m gpu_server.server --modules cotracker --preload cotracker   # ws :8765, tcp :8766
  ```
- Check it works without the simulator: `python -m pytest tests\test_gpu_server.py -q` (main env), or `python -m unittest tests.test_gpu_server` (in `env_lapa_tracking`, which also covers WS).

**3. RoMa v2 dense matcher (optional, re-detection, separate env).** [RoMa v2](https://github.com/Parskatt/RoMaV2) re-detects the handle after tracking is lost. It finds where a pre-occlusion view of the handle went in the current frame: 2.2 px median on the door scene, where NCC/SIFT fail (§13.12). It is a large model (DINOv3 ViT-L backbone, ~425 M params). It runs as the `romav2` module of the GPU server, in its own env:

- it needs **torch >= 2.4** (DINOv3 hub code; its package pins `torchvision>=0.23`), so it cannot share the CoTracker env on a CUDA 11.7 driver;
- matching takes ~5 s on CPU (turbo, fp32), or well under a second on a T4/A10-class GPU.

*3a. Create the RoMa env* (`vlm_roma`; any name works):
```
conda create -n vlm_roma python=3.12 -y
conda activate vlm_roma
# CPU (works everywhere, ~5 s per match):
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
# or CUDA (needs a recent driver):  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install numpy opencv-python-headless pillow matplotlib einops rich
pip install fastapi uvicorn websockets          # the gpu_server
```

*3b. Get the RoMa v2 code.* Clone it **outside** this repo and do **not** `pip install -e` it: its `torchvision>=0.23` pin may replace your torch. The server adds `<checkout>/src` to `sys.path` itself.
```
git clone https://github.com/Parskatt/RoMaV2 D:\Vision\Image_matching\RoMaV2
```
RoMa v2 hard-codes bf16, which is unsupported on a T4 and ~100x slow on CPU. The `romav2` module therefore rewrites `torch.bfloat16` in the checkout at load: fp32 on CPU, fp16 below sm80, bf16 otherwise. It keeps `*.py.orig` backups. Force a precision with `--set romav2.amp=fp32|fp16|bf16`.

*3c. Start the server and download the weights* (the first `load` fetches them via `torch.hub` into `TORCH_HOME`):
```
set TORCH_HOME=D:\Vision\Image_matching\cache\torch
<vlm_roma>\python.exe -m gpu_server.server --modules romav2 --ws 127.0.0.1:8775 --tcp 127.0.0.1:8776 ^
    --set romav2.root=D:\Vision\Image_matching\RoMaV2 --set romav2.setting=turbo --preload romav2
```
Run this from the repo root so `gpu_server` is importable. Settings are `turbo` (default, fastest), `fast`, `base` and `precise`. On the door scene, `base` was no more accurate than `turbo` and ~6x slower on CPU.

*3d. Use it.*
- In tracking: `python main.py --tracking cotracker roma --tracker3d pose_tracker`, or `--tracking template roma` on CPU.
  - RoMa runs only while the pose is red/black. It matches a banked pre-occlusion frame to the current one, then does a gated rigid re-fit and re-seeds the 2D trackers (§13.16).
  - The launcher auto-starts the RoMa server on `ws://127.0.0.1:8775/v1/ws` (`GPU_SERVER_ROMA_URL` to change) in the `vlm_roma` conda env. Point it elsewhere with `GPU_SERVER_ROMAV2_PYTHON=<python.exe>`, `GPU_SERVER_ROMAV2_PYTHONPATH` and `ROMAV2_ROOT=<RoMaV2 checkout>`, or start the server by hand as in 3c.
  - An unreachable server disables RoMa with one warning.
  - D4 door eval: it rescues the CPU `template` tracker (p95 0.118 → 0.088 m) and is neutral for CoTracker.
  - Eval flag: `run_tracking_eval.py --roma`.
- Render the re-detection on the sim pairs:
  ```
  python tests\tracking_tools\render_romav2_redetect.py outputs\tracking_probes\romav2_pairs\head_sweep\manifest.json --url tcp://127.0.0.1:8776
  ```
  It writes `outputs/tracking_video/door_redetect_romav2_*`.
- From Python:
  ```
  GpuClient("tcp://127.0.0.1:8776").call("romav2", "match", img_a=..., img_b=..., points_a=..., box=[x0, y0, x1, y1])
  ```
  It returns `points_b` and their `overlap` (confidence).
- No local GPU: run `tests/tracking_tools/romav2_redetect_colab.ipynb` on Colab (T4) or Kaggle (2xT4) with any image pair. `tests/tracking_tools/export_sim_pairs.py --upload` puts sim frames on imgbb; it needs `IMGBB_API_KEY`, from https://api.imgbb.com/ → "Get API key", set in the environment only.

**4. DINOv3 matcher (optional, study only, separate env).** Used only by the offline re-acquisition study (NCC vs DINOv3, `docs/plans/3d_tracking.md` §13.5). It is **not** wired into tracking and is **not** in `requirements.txt`. It gets its own conda env, like Genesis, because it needs a recent torch/transformers:
```
conda create -n vlm_dino python=3.11 -y
conda activate vlm_dino
pip install torch --index-url https://download.pytorch.org/whl/cpu   # or a CUDA wheel
pip install "transformers>=4.56" huggingface_hub opencv-python-headless numpy pillow
huggingface-cli login     # after accepting the licence of facebook/dinov3-vits16-pretrain-lvd1689m
```
Run study scripts with that env's interpreter directly (e.g. `C:\Users\<you>\.conda\envs\vlm_dino\python.exe script.py`), not `conda run`. Set `HF_HUB_DISABLE_SYMLINKS_WARNING=1` on Windows.

### API Keys and Environment Variables

The system talks to several third-party APIs. **Which keys you need depends entirely on the command line arguments you pass** (i.e. which model/provider you select) — you only need the keys for the providers you actually use. All of these services require creating an account with the provider first.

| Environment variable | Required when | Where to get it |
| --- | --- | --- |
| `OPENROUTER_API_KEY` | Any model prefixed with `or-` is used, e.g. `-lm or-google/gemini-3.6-flash`, `--review-provider vlm:or-openai/gpt-5.5`, `--planner-perception-vlm or-…` | [openrouter.ai/keys](https://openrouter.ai/keys) |
| `GEMINI_API_KEY` | Any model called directly against the Gemini API (names starting with `gemini-`), e.g. `--planner-perception-vlm gemini-3.8-flash` (the default) | [aistudio.google.com/apikey](https://aistudio.google.com/apikey) |
| `AWS_PROFILE`, `AWS_REGION` | Any AWS Bedrock model is used. `AWS_PROFILE` selects the local AWS credentials profile (default `default`), `AWS_REGION` the Bedrock region (default `eu-central-1`) | Your AWS account / `aws configure` |
| `AWS_BEDROCK_GUARDRAIL_ID` | Optional, Bedrock only — applies a Bedrock Guardrail to each invocation (with optional `AWS_BEDROCK_GUARDRAIL_VERSION`, default `DRAFT`) | AWS Bedrock console |
| `MOONDREAM_API_KEY` | `--seg-provider moondream` (the default segmentation provider) | [moondream.ai](https://moondream.ai/) console |
| `AZURE_OPENAI_API_KEY`, `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_API_VERSION`, `AZURE_OPENAI_DEPLOYMENT_NAME` | Any model prefixed with `azure-` is used, e.g. `-lm azure-gpt-5` (the default is `copilot-claude-opus-5.5`) | Your Azure OpenAI resource |
| `OPENAI_API_KEY` | Plain OpenAI models (e.g. `-lm gpt-4o`) | [platform.openai.com/api-keys](https://platform.openai.com/api-keys) |

Using `--seg-provider langsam` runs locally and needs no key.

**GitHub Copilot CLI (no API key).** Any model prefixed with `copilot-` — e.g. `-lm copilot-claude-opus-5`, `--review-provider vlm:copilot-gpt-5.4` — is served by the locally installed [`copilot` CLI](https://docs.github.com/copilot/how-tos/copilot-cli) using your existing `copilot` login, so no environment variable is needed (set `COPILOT_CLI_PATH` only if `copilot` is not on `PATH`). The suffix is passed straight to `copilot --model`, and `--reasoning-effort` maps to `--effort`; `--max-tokens` has no CLI equivalent and is ignored. Because the CLI takes a single prompt rather than a messages array, the conversation is replayed into a `copilot` session (`--session-id` / `--resume`) and images are attached as files (`--attachment`); see `llm_providers/copilot_cli.py`. Video is not supported on this path, so reviewers fall back to key frames.

**Local Qwen4 (no API key).** Use `-lm qwen4:127.0.0.1:18081` for planning or
`--planner-perception-vlm qwen4:127.0.0.1:18081` for scene perception. To also
override a task's wrist-pointing default, set `--wrist-pointing-model` to the
same value. The shared `llm_providers` checkout must include `local_qwen4.py`.
Use a trusted local server or an SSH-forwarded port.

Keys are read from the process environment; `main.py` calls `load_dotenv()` on startup, so the simplest option is a local `.env` file in the project root:
```
# .env  — placeholders only, never commit real keys
OPENROUTER_API_KEY=<your-openrouter-key>
GEMINI_API_KEY=<your-gemini-key>
MOONDREAM_API_KEY=<your-moondream-key>
AWS_PROFILE=<your-aws-profile>
AWS_REGION=<your-aws-region>
```
`.env` is listed in `.gitignore`. **Never commit real API keys or secrets to this repository** — use placeholders in any file that is checked in, and prefer environment variables or your OS keychain for the real values.

## 🦾 Running the Code

### Setting Your OpenAI API Key

If you use plain OpenAI models, set your OpenAI API key as an environment variable (or in `.env`):
```python
openai.api_key = os.getenv("OPENAI_API_KEY")
```
For every other provider (OpenRouter, Gemini, AWS Bedrock, Azure OpenAI, Moondream), see [API Keys and Environment Variables](#api-keys-and-environment-variables).

### Starting the Simulator

The following command will start the PyBullet simulator to run the system:
```
python main.py
```

The available arguments and their options are as follows:
- `--language_model` or `-lm`: select the language model from `gpt-4o`, `gpt-4o-mini`, `gpt-4-turbo`, `gpt-4` or `gpt-3.5-turbo`; default is `gpt-4o`. `gpt-4o` performs better than `gpt-4o-mini` but is slower and more expensive, and `gpt-4-turbo`, `gpt-4` and `gpt-3.5-turbo` are older versions of the GPT language model family. More model variants and details can be found [here](https://platform.openai.com/docs/models).
- `--robot` or `-r`: select the robot from `sawyer`, or `franka`; default is `sawyer`, which was used for the real-world experiments.
- `--mode` or `-m`: select the mode to run from `default`, or `debug`; default is `default`. The `debug` mode will start the PyBullet simulator with various debug windows which may be useful for visualisation.
- `--task`: select the scene/task. For the (legacy, unmaintained) MetaWorld backend (`-s metaworld`) this is the MetaWorld env id. For PyBullet/Genesis (`-s pybullet`/`-s genesis` — see [Simulators](#simulators-pybullet--genesis--adding-your-own)) it selects a **sim-env profile** (see below): `grasp`, `door` (aliases `sawyer_door_v3`, `franka_door`), or a namespaced Franka Kitchen task `franka_kitchen:<microwave|kettle|slide_cabinet|hinge_cabinet|light_switch|top_burner|bottom_burner>`. Franka Kitchen tasks force `-r franka`. An unknown id fails with the list of valid ones. `grasp` and `door` run identically on both PyBullet and Genesis.
- `--list-tasks`: print every selectable PyBullet sim-env task id (grouped by suite) and exit. The list is read from the registry, so it is always current:
```
python main.py --list-tasks
```

For the full argument reference, see [`document.md` §2](document.md).

### Opening a door with touch (Genesis)

The door task runs best on Genesis. There `open_door` pulls the grasped lever with the compliant touch pull
(`touch/pull.py`, `touch/recovery.py:open_with_touch`):
- The hand pulls with a limited force and stays compliant sideways, so the hinge itself steers it.
- No hinge position is assumed: it is fitted from the hand's own path.
- Slips are detected from the finger width and trigger a re-grasp.

Touch needs joint-torque control, which only the Genesis adapter has. On PyBullet (or with `--no-touch`),
`open_door` falls back to a hinge probe from depth plus `guarded_pull`.

```
python main.py -lm copilot-claude-opus-5.5 --seg-provider moondream --task door:hidden -r franka --sim genesis \
  --planner-perception-vlm copilot-gpt-6.1-terra --review-provider vlm:copilot-gpt-6.1-terra \
  --attempts 2 --max-planner-iter 4 --reasoning-effort medium -c "open the door"
```
- `--task door` has no occluding pole; `door:hidden` has one.
- `--touch` is on by default.
- Genesis needs the `vlm_genesis` conda env (see [Simulators](#simulators-pybullet--genesis--adding-your-own)).

### Simulation Environments (`sim_envs/`)

PyBullet scenes are defined as **sim-env profiles** under `sim_envs/`, selected by `--task`:

```
sim_envs/
  registry.py                     get_simenv(task_name) / list_task_ids()
  pybullet/
    base.py                       SimEnvBase - the profile interface
    grasp.py, door.py             the original YCB-grasp and Adroit-door scenes
    pb_utils.py                   camera-pose maths shared by all profiles
    franka_kitchen/               the 7 D4RL Franka Kitchen tasks
```

A profile owns everything scene-specific: assets, robot base/joint/EE start pose, head- and
wrist-camera framing, physics tuning, a per-step hook for coupled mechanisms, ground-truth
success criteria, and the 3D-coordinate-system paragraph given to the LLM. `env.py` keeps
only the generic simulator process and message loop. Adding a scene = adding one
`SimEnvBase` subclass plus a registry entry; no `env.py` or `main.py` changes.

Any scene can be inspected interactively, without the LLM stack:

```bash
python main.py --list-tasks                        # every selectable --task id
python env.py --task franka_kitchen:microwave      # GUI, drag joints, live task-state readout
python env.py --task door --disable-forces         # free the joints for mouse dragging
python env.py --task grasp --direct                # headless load smoke test
python env.py --help                               # also lists every available task id
```

Franka Kitchen assets live in `my_assets/franka_kitchen/`, ported from
[franka-kitchen-pybullet](https://github.com/kwonathan/franka-kitchen-pybullet); goals and
success thresholds follow the D4RL / Gymnasium-Robotics MuJoCo reference. See
[`document.md` §11](document.md) for camera/coordinate rationale, physics tuning and known
limitations.


Once the system and the models have been loaded upon starting the simulator, you will see the following prompt:
```
Enter a command:
```

Here, enter a command such as `pick the fruit in the middle`, or `place the apple in the bowl`.

Thereafter, no further human input is required.

After task execution, if the task was completed successfully, you will be able to enter another command. Note that this may result in exceeding the context length limit, as the new command is appended to the previous outputs of the LLM.

### Simulators (PyBullet / Genesis / adding your own)

`main.py --sim {pybullet,genesis,mujoco}` selects the physics engine (default `pybullet`). All three
back onto the **same** app logic (`env.py` / `robot.py` / `sim_envs/*`) through
`sim_adapter.SimAdapter` — a single abstract interface for load/step/render/debug-draw
primitives. Adding a scene or robot never means touching a simulator's API directly; you
call `self.sim.<primitive>()` and the adapter for the active `--sim` does the rest.

```
sim_adapter/
  base.py            SimAdapter ABC - the one interface env.py/robot.py talk to
  pybullet_adapter.py PyBulletAdapter - thin wrapper over `pybullet`
  genesis_adapter.py  GenesisAdapter - thin wrapper over `genesis`
  mujoco_adapter.py   MuJoCoAdapter - MuJoCo physics, IK and RGB-D capture
  camera_math.py      shared projection/view-matrix math (no simulator import)
  transforms.py       quaternion/euler convention conversions (xyzw<->wxyz, rad<->deg)
sim_envs/
  genesis/genesis_env.py   Genesis child-process bootstrap (own conda env; see below)
  mujoco/mujoco_env.py     MuJoCo child-process bootstrap (own Python env)
```

**PyBullet** runs in-process. **Genesis** needs its own conda env (`vlm_genesis` by
default — its dependencies collide with this repo's pinned `requirements.txt`), so it runs
as a child process talked to over a JSON-lines TCP transport
(`providers/json_ipc.py` + `providers/genesis_launcher.py`), the same pattern used for the
legacy MetaWorld server. Configure it the way `METAWORLD_PYTHON` is configured, via
environment variables (see `tests/README.md` for the full table):

| Env var | Default | Meaning |
|---|---|---|
| `GENESIS_PYTHON` | *(unset)* | Absolute path to the interpreter; wins over everything |
| `GENESIS_CONDA_ENV` | `vlm_genesis` | Conda env name to auto-discover |
| `GENESIS_HOST` / `GENESIS_PORT` | `127.0.0.1` / `8770` | Where the child serves IPC |

**Creating the `vlm_genesis` conda env:**
```bash
conda create -n vlm_genesis python=3.11 -y
conda activate vlm_genesis
pip install -r sim_envs/genesis/requirements.genesis.txt
```
On Windows, `setup_env\setup_everytime.bat` prefers `venvs\vlm_traj` over the named
`vlm_traj` Conda environment. It also uses `venvs\vlm_genesis\python.exe` for the
simulator when present, unless `GENESIS_PYTHON` or `GENESIS_CONDA_ENV` is already set.
To create a local prefix, use `conda create --prefix .\venvs\vlm_traj ...` or
`conda create --prefix .\venvs\vlm_genesis python=3.11` from the repository root.

`sim_envs/genesis/requirements.genesis.txt` pins Genesis's own dependencies (`genesis-world`),
kept isolated from this repo's `requirements.txt` on purpose. Re-run the `pip install` after
pulling changes to that file. To verify the install:
```bash
<vlm_genesis>/python.exe sim_envs/genesis/genesis_env.py --task door --direct
```

Any scene can be inspected interactively in either simulator, without the LLM stack:
```bash
python env.py --task door --sim pybullet              # PyBullet GUI (in-process)
<vlm_genesis>/python.exe sim_envs/genesis/genesis_env.py --task door   # Genesis GUI (own env)
<vlm_genesis>/python.exe sim_envs/genesis/genesis_env.py --task door --direct  # headless
```

**MuJoCo / MolmoSpaces** runs in a separate `vlm_mujoco` Python 3.11 environment and uses
the same JSON-lines IPC, on `127.0.0.1:8771` by default. Windows setup:

```bat
python -m venv venvs\vlm_mujoco
python -m pip --python venvs\vlm_mujoco\Scripts\python.exe install -r sim_envs\mujoco\requirements.mujoco.txt
venvs\vlm_mujoco\Scripts\python.exe -m sim_envs.molmospaces.download_assets --scene FloorPlan1
python main.py --task molmospaces:open_drawer -c "open the drawer"
```

`MUJOCO_PYTHON` overrides interpreter resolution; `MUJOCO_CONDA_ENV` selects a named
environment. Override the endpoint with `MUJOCO_HOST` / `MUJOCO_PORT`. The native Windows
asset cache defaults to `\molmo_assets` on the repository drive (use `MOLMOSPACES_ASSETS`
to override); other platforms use `cache/molmospaces`. Use a short path on Windows.

`molmospaces:*` selects MuJoCo and the Franka Panda automatically. Articulated tasks default
to the `FloorPlan1` kitchen; use `@FloorPlanN[:object]` for another scene/target, or `@Fridge_1`
for a standalone THOR object. Get an object archive with
`python -m sim_envs.molmospaces.download_assets --objects "Kitchen Objects"` in the MuJoCo env.
Use `--list-tasks` for available profiles or try `--sim mujoco --task grasp -r franka`
as a non-Molmo smoke test. The adapter uses contact and friction only; model geometry and task
metrics are for setup and child-side evaluation, not prompts. Mobile control, remote sim,
torque control and the native FR3 MJCF profile are not part of this release.
See [MolmoSpaces status](docs/status/molmospaces.md) for results and limitations.

**Adding another simulator** means implementing `SimAdapter` — nothing in
`env.py`, `robot.py` or `sim_envs/*` should need to change. In practice:
* Implement every `SimAdapter` abstract method (`sim_adapter/base.py`); reuse
  `camera_math.py`/`transforms.py` wherever the convention differs from PyBullet's
  (radians/xyzw/plain floats), the same way `GenesisAdapter` does for wxyz/degrees/tensors.
  MuJoCo's own quaternion convention is wxyz (like Genesis), so `transforms.py` needs no
  changes, just a call site.
* Register it in `sim_adapter/factory.py` and `sim_adapter.SUPPORTED_SIMS`.
* Decide in-process vs. child-process. If the bindings can share this repo's
  `requirements.txt`, the simulator can run in-process like PyBullet (simpler); if it needs
  conflicting pins, mirror the Genesis child-process pattern
  (`providers/genesis_launcher.py` + `sim_envs/genesis/genesis_env.py` are templates —
  swap the launched script and the `import genesis` guard).
* Add adapter semantics/cross-sim tests on the `dump_sim_state.py` pattern (same goldens,
  same tolerance split) and IPC contract coverage in `test_ipc_contract.py`
  (`IpcContractMixin` is already shared, sim-agnostic).
* Confirm depth semantics up front (`SimAdapter.depth_encoding`): MuJoCo's offscreen
  renderer returns linear depth like Genesis (`DEPTH_LINEAR_METRIC`), not PyBullet's
  non-linear `[0,1]` z-buffer (`DEPTH_OPENGL`) — get this wrong and 3D unprojection is
  silently corrupted rather than crashing (see `tests/test_genesis_camera_semantics.py`
  for how this was pinned for Genesis).

### Adding Other Robots

This repository only contains the code to run the system on the Sawyer and Franka Panda robots. However, the system is robot-agnostic, and you should be able to run it with any other robot arm you load in the simulator.

The Sawyer robot was cloned from [here](https://github.com/erwincoumans/pybullet_robots/tree/master/data/sawyer_robot).
The Franka Panda robot was cloned from [here](https://github.com/bulletphysics/bullet3/tree/master/examples/pybullet/gym/pybullet_data/franka_panda).

Other robots can be loaded in `robot.py` as follows:
```python
self.id = p.loadURDF("path/to/robot.urdf", self.base_start_position, self.base_start_orientation_q, useFixedBase=True)
```

Be sure to set the other attributes in the `Robot` class.

### Adding Other Objects

Currently, there are 5 objects in the repository available to load in the simulator. These objects are [YCB objects](https://www.ycbbenchmarks.com/), but PyBullet should support any URDF object files to be loaded in the simulation environment. If you would like to download more YCB objects, please refer to [this repository](https://github.com/kwonathan/ycb_urdfs), where you will be able to download the entire YCB object model set or build a subset of the object model set from scratch.

Make sure to have both the URDF files and the object asset files in the repository for the objects to load properly.

By default, the `002_master_chef_can` will be loaded in the environment.

If you would like to load more objects in the environment, you can modify the `config.py` file to define the object poses (see the `object_start_position` and `object_start_orientation_e` variables for the `002_master_chef_can` as an example). So, in the `config.py` file, you can add the following:
```python
# In the config.py file:
object2_start_position = [0.1, 0.5, 0.2]
object2_start_orientation_e = [0.0, 0.0, 0.0]
```

The objects are then loaded in the `Environment` class in the `env.py` file, using the `loadURDF` function. So, in the `env.py` file, you can add the following:
```python
# In the env.py file:
object2_start_position = config.object2_start_position
object2_start_orientation_q = p.getQuaternionFromEuler(config.object2_start_orientation_e)
object2_model = p.loadURDF("ycb_assets/003_cracker_box.urdf", object2_start_position, object2_start_orientation_q, useFixedBase=False, globalScaling=config.global_scaling)
```

### Adding Other LLMs

The system is also LLM-agnostic, and the paper investigates the performance of five of the most popular and currently available LLMs on the main prompt. The codebase requires minimal changes to add these other LLMs to the system: firstly, it may be helpful to add a function in `models.py` similar to `get_chatgpt_output` for the desired LLM; secondly, all calls to `get_chatgpt_output` in `api.py` and `main.py` should be changed accordingly.

The API documentation for the Gemini models can be found [here](https://ai.google.dev/gemini-api/docs). The API reference can be found [here](https://ai.google.dev/api?lang=python). You can create API keys for the Gemini models [here](https://aistudio.google.com/apikey). You can also refer to information on OpenAI compatibility [here](https://ai.google.dev/gemini-api/docs/openai), and the model variants [here](https://ai.google.dev/gemini-api/docs/models).

The API documentation and reference for the Claude models can be found [here](https://docs.anthropic.com/en/home). You can create API keys for the Claude models [here](https://console.anthropic.com/settings/keys). You can also refer to information on the model variants [here](https://docs.anthropic.com/en/docs/about-claude/models/all-models).

The API documentation for the Llama models can be found [here](https://www.llama.com/docs/overview/). The Llama models can be downloaded [here](https://www.llama.com/llama-downloads/). You can also refer to information on the model variants [here](https://www.llama.com/docs/model-cards-and-prompt-formats/).

## 🖥 Code Structure

The full system will run in two processes, so that both planning and execution can be performed simultaneously for faster task completion, and so that it is possible to interact with the simulation environment during LLM inference.

Firstly, the main process (`MainProcess`) will handle the main logic of the system, such as calling the LLM to predict the trajectory of end-effector poses, and calculating the poses of the relevant objects to provide to the LLM to determine whether the task was completed successfully or not. It will also execute available robot-agnostic API functions such as `detect_object` and `execute_trajectory`, and if they require interaction with the simulation environment, the relevant data will be exchanged with the environment process.

The environment process (`EnvProcess`) will handle the different events called by the main process in the simulation environment. These include actuating the gripper, executing a trajectory in the environment, or capturing images for object detection or task success detection.

Further, it should facilitate adapting this codebase to allow the system to run on a real robot, as the `api.py` and `main.py` files can be kept largely the same, and only the `env.py` and `robot.py` files would need to be changed for use in the real world.

## 📚 Citation

Please consider citing our work if you found it useful!
```bibtex
@ARTICLE{Kwon2024Language,
  author={Kwon, Teyun and Di Palo, Norman and Johns, Edward},
  journal={IEEE Robotics and Automation Letters},
  title={Language Models as Zero-Shot Trajectory Generators},
  year={2024},
  volume={9},
  number={7},
  pages={6728-6735},
  doi={10.1109/LRA.2024.3410155},
  ISSN={2377-3766},
  month={July}
}
```
