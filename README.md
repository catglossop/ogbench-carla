# HARP and FLUTE for CARLA

This repository runs Bench2Drive and Fail2Drive through a Gymnasium wrapper around the CARLA leaderboard. HARP uses hindsight feedback to update the high-level driving policy. FLUTE uses a Qwen critic to select among candidate actions.

## Python setup

Use a Linux x86-64 machine with an NVIDIA driver that supports Vulkan, Git, Git LFS, `uv`, and Xvfb. On Ubuntu, install Xvfb and the Vulkan loader with `sudo apt install xvfb libvulkan1`. Run the commands below from the checkout unless a command specifies another directory. Use a filesystem with room for the simulators and model caches.

```bash
git clone --branch release git@github.com:catglossop/ogbench-carla.git
cd ogbench-carla
GIT_LFS_SKIP_SMUDGE=1 uv sync --locked --python 3.11
```

The lockfile installs Bench2Drive and Fail2Drive. Install the FLUTE critic separately if you want to use it in policy evaluation.

## Bench2Drive on CARLA 0.9.16

Download the Linux simulator and matching additional maps from the [CARLA 0.9.16 release](https://github.com/carla-simulator/carla/releases/tag/0.9.16). The additional maps contain Town12 and Town13, which the benchmark uses.

```bash
set -o pipefail
export CARLA_ROOT="$HOME/simulators/carla-0.9.16"
mkdir -p "$CARLA_ROOT"
carla_download=https://carla-releases.s3.us-east-005.backblazeb2.com/Linux
curl -fL "$carla_download/CARLA_0.9.16.tar.gz" | tar -xz -C "$CARLA_ROOT"
curl -fL "$carla_download/AdditionalMaps_0.9.16.tar.gz" | tar -xz -C "$CARLA_ROOT"
```

List routes, then run a short hardware check with CARLA’s BasicAgent. Choose an available Vulkan adapter with `--adapter`. The wrapper starts and shuts down its own CARLA and Xvfb processes.

```bash
.venv/bin/python smoke_test.py --list-routes bench2drive
.venv/bin/python smoke_test.py --route parking-cut-in-001 --adapter 0
```

## Fail2Drive on its packaged simulator

Use the [official Fail2Drive simulator archive](https://huggingface.co/datasets/SimonGer/Fail2Drive) for all Fail2Drive scenarios, including animal routes. It is a modified CARLA 0.9.15 build with its own props, animal blueprints, and scenario behavior. Keep the 0.9.16 installation for Bench2Drive. If you previously set `CARLA_PYTHON_API_ROOT`, unset it when switching simulator installations.

```bash
set -o pipefail
export FAIL2DRIVE_ROOT="$HOME/simulators/fail2drive"
mkdir -p "$FAIL2DRIVE_ROOT"
curl -fL https://huggingface.co/datasets/SimonGer/Fail2Drive/resolve/main/fail2drive_simulator.tar.gz \
  | tar -xz -C "$FAIL2DRIVE_ROOT"

uv venv --python 3.10 .venv-carla-0915
GIT_LFS_SKIP_SMUDGE=1 uv pip install --python .venv-carla-0915/bin/python \
  'carla==0.9.15' 'numpy<2' 'setuptools<81' 'gymnasium==0.29.1' \
  'py-trees==0.8.3' 'opencv-python<4.12' pyyaml scipy absl-py \
  'bench2drive @ git+https://github.com/catglossop/Bench2Drive.git@8ec4647b358f48ec76f93bb96fba68fe8bb00109' \
  'fail2drive @ git+https://github.com/catglossop/fail2drive.git@ffe9e095ab9733688b519f6affb86ea0f6e7a37a'
```

```bash
.venv-carla-0915/bin/python smoke_test.py --list-routes fail2drive
CARLA_ROOT="$FAIL2DRIVE_ROOT" .venv-carla-0915/bin/python smoke_test.py \
  --route generalization-wall-1097 --adapter 0
CARLA_ROOT="$FAIL2DRIVE_ROOT" .venv-carla-0915/bin/python smoke_test.py \
  --route generalization-animals-1076 --adapter 0 --steps 1500 --expect-animal
```

Use `--steps` for a longer drive and `--output` to select the directory for leaderboard records. The default location is `exp/smoke`. The checks exercise the scenario, camera, and ego control. The output includes a camera frame. With `--expect-animal`, the check requires the XML’s animal blueprint to spawn and enter the front camera’s field of view, and saves the closest frame for visual inspection. For simultaneous runs, assign each one a distinct `--port` and `--display`.

## Train or evaluate a driving policy

Install the optional policy dependencies.

```bash
GIT_LFS_SKIP_SMUDGE=1 uv sync --locked --extra steervla --extra simlingo
```

Set `STEERVLA_HL_CHECKPOINT` and `STEERVLA_LL_CHECKPOINT` to the high-level and low-level checkpoint paths. Each path can point to a run directory or a weights file with its Hydra config. The hybrid policy uses an OpenPI low-level checkpoint instead. Set `OPENPI_CHECKPOINT` to the Orbax checkpoint step directory containing `params/` and select `impls/configs/steervla_mixed_eval_config.py` for that policy. Set `OPENPI_ACTOR_CONFIG` to the checkpoint's Pi0-CoT configuration if it differs from the default `pi05_steervla_cot_simplified_reasoning_no_ego_history`.

The SteerVLA JAX runtime is bundled with the repository. Its first run downloads the PaliGemma tokenizer and, for checkpoints that use FAST action tokens, the FAST tokenizer. Set `OPENPI_DATA_HOME` and `HF_HOME` to put their caches on a separate disk.

For Fail2Drive, export `CARLA_ROOT="$FAIL2DRIVE_ROOT"` and `CARLA_ENV_SUBPROCESS_PYTHON="$PWD/.venv-carla-0915/bin/python"`. For Bench2Drive, use the CARLA 0.9.16 directory and leave `CARLA_ENV_SUBPROCESS_PYTHON` unset. Choose available GPU indices with `--train-gpu` and `--render-adapter`.

### HARP hindsight training

Set `GEMINI_API_KEY` for the hindsight reviewer. To train the high-level policy on one Fail2Drive route, run:

```bash
./run_carla.sh --agent-config impls/configs/simlingo_steervla_cast_relabel_train_config.py \
  --route generalization-wall-1097 --train-mode rl --critic-mode none \
  --eval-only false --enable-updates true --train-gpu 0 --render-adapter 0
```

Set `STEERVLA_HL_REPLAY_ROOT` if you have an offline high-level replay pool. HARP writes relabeled training samples and high-level checkpoints to the run directory.

### FLUTE candidate selection

Start the critic using the [FLUTE setup instructions](FLUTE/README.md), then run the FLUTE agent. It samples candidates from the frozen driving policy and executes the chunk selected by Qwen.

```bash
./run_carla.sh --agent-config impls/configs/simlingo_steervla_qwen_bon_eval_config.py \
  --route generalization-wall-1097 --train-mode rl --critic-mode none \
  --eval-only true --enable-updates false --train-gpu 0 --render-adapter 0 \
  --qwen-bon-url http://127.0.0.1:18765 \
  -- --bon_qwen_label_source=subtask
```

### Benchmark route sets

The paper's 16-route subsets are listed in `data/harp_flute_bench2drive.txt` and `data/harp_flute_fail2drive.txt`. To preview a leaderboard run, use:

```bash
.venv/bin/python run_leaderboard.py --dry-run --routes @data/harp_flute_bench2drive.txt
```

## Acknowledgments

The environment and leaderboard integrations build on [OGBench](https://github.com/seohongpark/ogbench), [Bench2Drive](https://github.com/Thinklab-SJTU/Bench2Drive), and [Fail2Drive](https://github.com/autonomousvision/fail2drive).
