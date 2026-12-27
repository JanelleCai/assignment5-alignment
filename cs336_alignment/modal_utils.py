"""Modal helpers for running assignment 5 jobs.

Example usage:

import sys
from cs336_alignment.modal_utils import app, quote_command, submit_commands

def build_run_commands(args):
    # Suppose args.seeds = '0,1,2,3'
    return [
        [sys.executable, "-u", "scripts/grpo.py", "--seed", seed]
        for seed in args.seeds.split(',')
    ]

@app.local_entrypoint(name=...)
def modal_main(*argv: str) -> None:
    args = make_parser().parse_args(list(argv))
    commands = build_run_commands(args)
    submit_commands(commands)
"""

from __future__ import annotations

import os
import shlex
import subprocess

import modal


# Only used to give the Modal app / volume unique names; any string works on a personal account.
SUNET_ID = "personal"
if SUNET_ID == "TODO":
    raise ValueError("Please set SUNET_ID in cs336_alignment/modal_utils.py before running Modal jobs.")


# Override per launch, e.g. MODAL_GPU=L4 for cheap inference-only jobs. B200:2 is sized for GRPO.
GPU = os.environ.get("MODAL_GPU", "B200:2")
MAX_CONTAINERS = 4
REMOTE_ROOT = "/root"
RUN_TIMEOUT_SECONDS = 2 * 60 * 60
WANDB_SECRET_NAME = "wandb"

app = modal.App(f"cs336-a5-rlvr-{SUNET_ID}")
# wandb is not attached to run_command for now. To use it later (e.g. GRPO), create the secret with
# `modal secret create wandb WANDB_API_KEY=...` and add `secrets=[wandb_secret]` to run_command.
# Kept defined because modal_utils_safety.py imports it; it is lazy and only looked up if a function uses it.
wandb_secret = modal.Secret.from_name(WANDB_SECRET_NAME)

# Anything a job writes under outputs/ (relative to the repo root) is persisted here.
# Download with: modal volume get cs336-a5-outputs-<SUNET_ID> <remote_path> <local_path>
OUTPUTS_MOUNT_PATH = f"{REMOTE_ROOT}/outputs"
outputs_volume = modal.Volume.from_name(f"cs336-a5-outputs-{SUNET_ID}", create_if_missing=True)

# HuggingFace token, so model downloads are authenticated. Create once with:
#   modal secret create huggingface HF_TOKEN=hf_...
HF_SECRET_NAME = "huggingface"
hf_secret = modal.Secret.from_name(HF_SECRET_NAME)

# HuggingFace cache (HF_HOME) lives on a volume, so each model is downloaded once and reused by later runs.
HF_CACHE_MOUNT_PATH = "/hf_cache"
hf_cache_volume = modal.Volume.from_name(f"cs336-a5-hf-cache-{SUNET_ID}", create_if_missing=True)

image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.9.1-devel-ubuntu22.04",
        add_python="3.12",
    )
    .uv_sync(extras=["gpu"])
    # Modal re-imports this module inside the container, so the launch-time settings must be
    # baked into the image so the remote side sees the same values as the launching machine.
    .env({"MODAL_GPU": GPU, "HF_HOME": HF_CACHE_MOUNT_PATH})
    .workdir(REMOTE_ROOT)
    .add_local_dir("cs336_alignment", f"{REMOTE_ROOT}/cs336_alignment")
    .add_local_dir("configs", f"{REMOTE_ROOT}/configs")
    .add_local_dir("data", f"{REMOTE_ROOT}/data")
    .add_local_dir("experiments", f"{REMOTE_ROOT}/experiments")
    .add_local_dir("scripts", f"{REMOTE_ROOT}/scripts")
    .add_local_file("pyproject.toml", f"{REMOTE_ROOT}/pyproject.toml")
    .add_local_file("uv.lock", f"{REMOTE_ROOT}/uv.lock")
)
image = image.add_local_file("AGENTS.md", f"{REMOTE_ROOT}/AGENTS.md")
image = image.add_local_file("CLAUDE.md", f"{REMOTE_ROOT}/CLAUDE.md")


def quote_command(command: list[str]) -> str:
    return " ".join(shlex.quote(part) for part in command)


@app.function(
    image=image,
    gpu=GPU,
    timeout=RUN_TIMEOUT_SECONDS,
    max_containers=MAX_CONTAINERS,
    secrets=[hf_secret, wandb_secret],
    volumes={OUTPUTS_MOUNT_PATH: outputs_volume, HF_CACHE_MOUNT_PATH: hf_cache_volume},
)
def run_command(command: list[str]) -> str:
    command_str = quote_command(command)
    print(command_str, flush=True)
    try:
        subprocess.run(command, check=True)
    finally:
        outputs_volume.commit()
        hf_cache_volume.commit()
    return command_str


def submit_commands(commands: list[list[str]]) -> None:
    print(
        f"Submitting {len(commands)} Modal jobs "
        f"with max_containers={MAX_CONTAINERS}, gpu={GPU}, "
        f"timeout={RUN_TIMEOUT_SECONDS}s.",
        flush=True,
    )
    failures = []
    for idx, result in enumerate(run_command.map(commands, return_exceptions=True)):
        command = commands[idx]
        command_str = quote_command(command)
        if isinstance(result, BaseException):
            print(f"Failed: {command_str}", flush=True)
            print(f"Error: {result!r}", flush=True)
            failures.append(command_str)
        else:
            print(f"Completed: {result}", flush=True)

    if failures:
        print(f"{len(failures)} of {len(commands)} Modal jobs failed.", flush=True)
        raise SystemExit(1)
