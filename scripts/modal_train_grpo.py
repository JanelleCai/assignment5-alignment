"""Launch GRPO training runs on Modal (one container per seed).

Usage (from the repo root):
    # tiny smoke test
    uv run modal run scripts/modal_train_grpo.py --seeds 0 --smoke

    # full runs, 4 seeds in parallel
    uv run modal run scripts/modal_train_grpo.py --seeds 0,1,2,3

    # extra config overrides are passed straight through to train_grpo.py
    uv run modal run scripts/modal_train_grpo.py --seeds 0 --set training.num_rollout_steps=50

Outputs land in the Modal volume cs336-a5-outputs-<SUNET_ID> under grpo/.
"""

import argparse

from cs336_alignment.modal_utils import app, submit_commands

# Small enough to finish in a few minutes, big enough to exercise every code path
# (multiple steps, gradient accumulation, eval at every step).
SMOKE_OVERRIDES = [
    "training.num_rollout_steps=3",
    "training.rollout_batch_size=64",
    "training.train_batch_size=64",
    "training.gradient_accumulation_steps=8",
    "data.n_val_examples=64",
    "eval.eval_every=1",
    'logging.run_name="smoke"',
]


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/grpo_gsm8k.toml")
    parser.add_argument("--seeds", default="0", help="Comma-separated seeds; one Modal job per seed.")
    parser.add_argument("--smoke", action="store_true", help="Tiny run to check the pipeline end to end.")
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="SECTION.KEY=VALUE")
    return parser


def build_run_commands(args: argparse.Namespace) -> list[list[str]]:
    commands = []
    for seed in args.seeds.split(","):
        overrides = [f"training.seed={seed}"]
        if args.smoke:
            overrides += SMOKE_OVERRIDES
        overrides += args.overrides
        command = ["python", "-u", "scripts/train_grpo.py", "--config", args.config]
        for o in overrides:
            command += ["--set", o]
        commands.append(command)
    return commands


@app.local_entrypoint()
def modal_main(*argv: str) -> None:
    args = make_parser().parse_args(list(argv))
    submit_commands(build_run_commands(args))
