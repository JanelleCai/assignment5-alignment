"""Launch the GSM8K prompting baselines on Modal (one container per prompt).

Usage (from the repo root):
    MODAL_GPU=L4 uv run modal run scripts/modal_prompting_baselines.py --limit 20
    MODAL_GPU=L4 uv run modal run scripts/modal_prompting_baselines.py

Outputs land in the Modal volume cs336-a5-outputs-<SUNET_ID> under prompting_baselines/.
"""

import argparse

from cs336_alignment.modal_utils import app, submit_commands

PROMPTS = ["question_only", "r1_zero", "r1_zero_three_shot"]


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompts", default=",".join(PROMPTS), help="Comma-separated subset of prompts to run.")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    return parser


def build_run_commands(args: argparse.Namespace) -> list[list[str]]:
    commands = []
    for prompt in args.prompts.split(","):
        command = [
            "python", "-u", "scripts/evaluate_prompting_baselines.py",
            "--prompt", prompt,
            "--seed", str(args.seed),
            "--output-dir", "outputs/prompting_baselines",
        ]
        if args.limit is not None:
            command += ["--limit", str(args.limit)]
        commands.append(command)
    return commands


@app.local_entrypoint()
def modal_main(*argv: str) -> None:
    args = make_parser().parse_args(list(argv))
    submit_commands(build_run_commands(args))
