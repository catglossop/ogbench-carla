# HARP and FLUTE for CARLA

This repository runs Bench2Drive and Fail2Drive through a Gymnasium wrapper around the CARLA leaderboard. HARP uses hindsight feedback to update the high-level driving policy. FLUTE uses a Qwen critic to select among candidate actions.

## Python setup

Use a Linux x86-64 machine with an NVIDIA driver that supports Vulkan, Git, Git LFS, `uv`, and Xvfb. On Ubuntu, install Xvfb and the Vulkan loader with `sudo apt install xvfb libvulkan1`. Run the commands below from the checkout unless a command specifies another directory. Use a filesystem with room for the simulators and model caches.

```bash
git clone --branch release git@github.com:catglossop/ogbench-carla.git
cd ogbench-carla
GIT_LFS_SKIP_SMUDGE=1 uv sync --locked --python 3.11
```

The lockfile installs the project’s Bench2Drive and Fail2Drive forks at pinned revisions. The FLUTE critic is included in `qwen-critic/` from the `iclr` snapshot at `f6b59b7`. It has its own Python environment and lockfile.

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

If you already have the separate Fail2Drive loose-content ZIP, `./install_f2d_content.sh "$CARLA_ROOT" /path/to/content.zip` overlays the custom props onto CARLA 0.9.16. Use the Fail2Drive simulator for the animal routes.

## Policy runs

Install the optional policy dependencies in the Python 3.11 environment.

```bash
GIT_LFS_SKIP_SMUDGE=1 uv sync --locked --extra steervla --extra simlingo
```

Policy runs require the original actor checkpoints and, for a hierarchical InternVL2 actor, an external [simlingo-steervla checkout](https://github.com/skybhh19/simlingo-steervla/tree/f146ff15ff60f1aa38f4c47d1a93dfbe825ffdbf). Set `SIMLINGO_SOURCE_ROOT` to that checkout and `STEERVLA_HL_CHECKPOINT` to the InternVL2 high-level run or weights path. The hierarchical InternVL2 actor also needs `STEERVLA_LL_CHECKPOINT`. The hybrid actor uses an OpenPI low-level checkpoint supplied through `--steervla-checkpoint` and the associated `--steervla-actor-config`. HARP updates also require `GEMINI_API_KEY` and access to the replay pools referenced by the selected training configuration.

Use `run_leaderboard.py` for frozen-policy evaluation. `--slots` pairs a local JAX device index with a CARLA Vulkan adapter index, for example `0:0`. The paper’s two main 16-route subsets are in `data/harp_flute_bench2drive.txt` and `data/harp_flute_fail2drive.txt`. Preview a run without loading weights or starting CARLA.

```bash
.venv/bin/python run_leaderboard.py --dry-run --routes @data/harp_flute_bench2drive.txt
```

For Fail2Drive policy runs, set `CARLA_ROOT="$FAIL2DRIVE_ROOT"` and `CARLA_ENV_SUBPROCESS_PYTHON="$PWD/.venv-carla-0915/bin/python"` on the command. That keeps policy inference in Python 3.11 and the simulator client in Python 3.10. Use `./run_carla.sh --help` for single-route HARP and FLUTE options. For FLUTE, start the critic using the [Qwen critic instructions](qwen-critic/README.md) and pass `--bon-qwen-select true --qwen-bon-url http://127.0.0.1:18765` to `run_carla.sh`.

## Acknowledgments

The environment and leaderboard integrations build on [OGBench](https://github.com/seohongpark/ogbench), [Bench2Drive](https://github.com/Thinklab-SJTU/Bench2Drive), and [Fail2Drive](https://github.com/autonomousvision/fail2drive).
