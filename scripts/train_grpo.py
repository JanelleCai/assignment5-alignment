"""Run the GRPO training loop from a TOML config.

Usage:
    uv run python scripts/train_grpo.py --config configs/grpo_gsm8k.toml
    uv run python scripts/train_grpo.py --config configs/grpo_gsm8k.toml \
        --set training.seed=1

Each `--set section.key=value` override has its value parsed as TOML, so
numbers/bools/lists work as-is and strings need quotes (e.g. '"foo"').
Bare words that aren't valid TOML are kept as plain strings.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import random
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
import time

import numpy as np
import torch

from cs336_alignment.checkpoint import get_model_and_tokenizer
from cs336_alignment.vllm_utils import VLLMServer
from cs336_alignment import grpo
from cs336_alignment.drgrpo_grader import question_only_reward_fn, r1_zero_reward_fn


PROMPTS = {
    "question_only":      ("cs336_alignment/prompts/question_only.prompt",             question_only_reward_fn),
    "r1_zero":            ("cs336_alignment/prompts/r1_zero.prompt",                   r1_zero_reward_fn),
    "r1_zero_three_shot": ("cs336_alignment/prompts/r1_zero_three_shot_gsm8k.prompt",  r1_zero_reward_fn),
}


# ---------------------------------------------------------------------------
# Config schema
# ---------------------------------------------------------------------------


@dataclass
class ModelConfig:
    name: str = "allenai/OLMo-2-0425-1B"
    dtype: str = "bfloat16"
    policy_device: str = "cuda:0"
    vllm_gpu: int = 1
    vllm_gpu_memory_utilization: float = 0.9


@dataclass
class DataConfig:
    prompt: str = "r1_zero"
    train_path: str = "data/gsm8k/train.jsonl"
    val_path: str = "data/gsm8k/test.jsonl"
    n_train_examples: int | None = 6400
    n_val_examples: int | None = 1024


@dataclass
class SamplingConfig:
    temperature: float = 1.0
    top_p: float = 1.0
    max_tokens: int = 512
    stop: list[str] = field(default_factory=lambda: ["</answer>"])
    include_stop_str_in_output: bool = True


@dataclass
class TrainingConfig:
    seed: int = 0
    num_rollout_steps: int = 200
    learning_rate: float = 1e-5
    betas: list[float] = field(default_factory=lambda: [0.9, 0.95])
    weight_decay: float = 0.0
    rollout_batch_size: int = 256
    train_batch_size: int = 256
    group_size: int = 8
    gradient_accumulation_steps: int = 32
    max_grad_norm: float | None = 1.0
    # stop the run after this many consecutive skipped (non-finite grad) steps
    max_consecutive_skips: int = 3


@dataclass
class GRPOConfig:
    baseline: str = "mean"
    advantage_normalizer: str = "std"
    advantage_eps: float = 1e-6
    importance_reweighting_method: str = "none"
    cliprange: float | None = 0.2
    loss_normalization: str = "sequence"
    normalization_constant: int | None = None


@dataclass
class EvalConfig:
    eval_every: int = 10
    log_rollouts_every: int = 40
    n_rollouts_to_log: int = 8


@dataclass
class LoggingConfig:
    output_dir: str = "outputs/grpo"
    wandb_project: str = "cs336-a5-grpo"
    wandb_entity: str | None = None
    run_name: str | None = None
    use_wandb: bool = True


@dataclass
class Config:
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    sampling: SamplingConfig = field(default_factory=SamplingConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    grpo: GRPOConfig = field(default_factory=GRPOConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)

    # Derived convenience values -------------------------------------------
    @property
    def n_prompts_per_rollout_batch(self) -> int:
        return self.training.rollout_batch_size // self.training.group_size

    @property
    def run_name(self) -> str:
        return self.logging.run_name or f"grpo_seed{self.training.seed}"

    @property
    def microbatch_size(self) -> int:
        return self.training.train_batch_size // self.training.gradient_accumulation_steps

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


# ---------------------------------------------------------------------------
# Loading / overrides / validation
# ---------------------------------------------------------------------------


def _build_section(cls: type, values: dict[str, Any], section: str):
    known = {f.name for f in dataclasses.fields(cls)}
    unknown = set(values) - known
    if unknown:
        raise ValueError(f"Unknown key(s) in [{section}]: {sorted(unknown)}. Known: {sorted(known)}")
    return cls(**values)


def _parse_override_value(raw: str) -> Any:
    try:
        return tomllib.loads(f"v = {raw}")["v"]
    except tomllib.TOMLDecodeError:
        return raw  # treat as a bare string


def apply_overrides(raw: dict[str, Any], overrides: list[str]) -> dict[str, Any]:
    for item in overrides:
        if "=" not in item or "." not in item.split("=", 1)[0]:
            raise ValueError(f"Override must look like section.key=value, got: {item!r}")
        dotted, value = item.split("=", 1)
        section, key = dotted.strip().split(".", 1)
        raw.setdefault(section, {})[key] = _parse_override_value(value.strip())
    return raw


def load_config(path: str | Path, overrides: list[str] | None = None) -> Config:
    with open(path, "rb") as f:
        raw = tomllib.load(f)
    raw = apply_overrides(raw, overrides or [])

    section_types = {f.name: f.type for f in dataclasses.fields(Config)}
    unknown_sections = set(raw) - set(section_types)
    if unknown_sections:
        raise ValueError(f"Unknown config section(s): {sorted(unknown_sections)}")

    sections = {}
    for f in dataclasses.fields(Config):
        cls = f.default_factory().__class__  # type: ignore[misc]
        sections[f.name] = _build_section(cls, raw.get(f.name, {}), f.name)
    cfg = Config(**sections)
    validate_config(cfg)
    return cfg


def validate_config(cfg: Config) -> None:
    t, g = cfg.training, cfg.grpo
    if cfg.data.prompt not in PROMPTS:
        raise ValueError(f"data.prompt must be one of {list(PROMPTS)}, got {cfg.data.prompt!r}")
    if t.rollout_batch_size % t.group_size != 0:
        raise ValueError("training.rollout_batch_size must be divisible by training.group_size")
    if t.train_batch_size % t.gradient_accumulation_steps != 0:
        raise ValueError("training.train_batch_size must be divisible by training.gradient_accumulation_steps")
    if g.importance_reweighting_method == "none" and t.train_batch_size != t.rollout_batch_size:
        raise ValueError(
            "On-policy (importance_reweighting_method='none') requires "
            "train_batch_size == rollout_batch_size"
        )
    if g.loss_normalization == "constant" and g.normalization_constant is None:
        raise ValueError("grpo.normalization_constant is required when loss_normalization='constant'")
    if g.importance_reweighting_method in ("grpo", "gspo") and g.cliprange is None:
        raise ValueError("grpo.cliprange is required for 'grpo'/'gspo' reweighting")
    if cfg.logging.use_wandb:
        try:
            import wandb  # noqa: F401
        except ImportError as e:
            raise ImportError("logging.use_wandb=true but wandb isn't installed (uv sync --extra gpu)") from e


# ---------------------------------------------------------------------------
# Bookkeeping helpers
# ---------------------------------------------------------------------------


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_run_dir(cfg: Config) -> Path:
    run_dir = Path(cfg.logging.output_dir) / cfg.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    # Save the fully-resolved config (after overrides) next to the outputs.
    (run_dir / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2) + "\n")
    return run_dir


def init_wandb(cfg: Config):
    if not cfg.logging.use_wandb:
        return None
    import wandb

    return wandb.init(
        project=cfg.logging.wandb_project,
        entity=cfg.logging.wandb_entity,
        name=cfg.run_name,
        config=cfg.to_dict(),
    )


def load_jsonl(path: str | Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def extract_gsm8k_answer(answer: str) -> str:
    return answer.split("####")[-1].strip()


def load_split(path: str, template: str, limit: int | None) -> tuple[list[str], list[str]]:
    """Return (prompts, ground_truths) for a GSM8K-style jsonl file."""
    examples = load_jsonl(path)
    if limit is not None:
        examples = examples[:limit]
    prompts = [template.format(question=ex["question"]) for ex in examples]
    ground_truths = [extract_gsm8k_answer(ex["answer"]) for ex in examples]
    return prompts, ground_truths


def group_stats(responses: list[str], rewards: list[float], group_size: int) -> dict[str, float]:
    """Per-group diagnostics. Assumes each group's responses are contiguous."""
    n_groups = len(responses) // group_size
    zero_var = 0
    for g in range(n_groups):
        sl = slice(g * group_size, (g + 1) * group_size)
        zero_var += len(set(rewards[sl])) == 1
    return {
        # groups where every response got the same reward -> all advantages 0 -> no gradient
        "frac_zero_reward_var_groups": zero_var / n_groups,
    }


def log_rollouts(
    run,
    run_dir: Path,
    step: int,
    split: str,
    prompts: list[str],
    completions: list,
    ground_truths: list[str],
    reward_dicts: list[dict[str, float]],
    n: int,
) -> dict[str, Any]:
    """Append the first n rollouts to <run_dir>/rollouts_<split>.jsonl and return a wandb Table entry.

    Rollouts for the same prompt are contiguous, so for train with n == group_size this is
    one full group (useful for seeing how responses to the same question differ).
    """
    records = [
        {
            "step": step,
            "prompt": p,
            "response": c.text,
            "ground_truth": gt,
            "reward": r["reward"],
            "format_reward": r["format_reward"],
            "answer_reward": r["answer_reward"],
            "num_tokens": len(c.token_ids),
            "finish_reason": c.finish_reason,
        }
        for p, c, gt, r in list(zip(prompts, completions, ground_truths, reward_dicts))[:n]
    ]
    with open(run_dir / f"rollouts_{split}.jsonl", "a") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")

    if run is None:
        return {}
    import wandb

    columns = list(records[0].keys()) if records else []
    table = wandb.Table(columns=columns, data=[[rec[c] for c in columns] for rec in records])
    return {f"rollouts/{split}": table}


def make_sampling_params(cfg: Config, n: int, seed: int) -> dict[str, Any]:
    s = cfg.sampling
    params: dict[str, Any] = {
        "temperature": s.temperature,
        "top_p": s.top_p,
        "max_tokens": s.max_tokens,
        "n": n,
        "seed": seed,
    }
    if s.stop:
        params["stop"] = s.stop
        params["include_stop_str_in_output"] = s.include_stop_str_in_output
    return params


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, help="Path to a TOML config file.")
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="SECTION.KEY=VALUE",
        help="Override a config value (repeatable).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config, args.overrides)
    print(json.dumps(cfg.to_dict(), indent=2))

    set_seed(cfg.training.seed)
    run_dir = make_run_dir(cfg)
    run = init_wandb(cfg)

    prompt_path, reward_fn = PROMPTS[cfg.data.prompt]
    template = Path(prompt_path).read_text()
    train_prompts, train_gts = load_split(cfg.data.train_path, template, cfg.data.n_train_examples)
    val_prompts, val_gts = load_split(cfg.data.val_path, template, cfg.data.n_val_examples)
    print(f"Loaded {len(train_prompts)} train / {len(val_prompts)} val examples; run dir: {run_dir}")

    # load policy + tokenizer
    policy, tokenizer = get_model_and_tokenizer(cfg.model.name, cfg.model.policy_device)
    # set model to training mode
    policy.train()

    # build optimizer   
    optimizer = torch.optim.AdamW(
        policy.parameters(),
        lr=cfg.training.learning_rate, 
        betas=cfg.training.betas,
        weight_decay=cfg.training.weight_decay,
    )

    # start server and init weight sync
    server = VLLMServer(
        model_id=cfg.model.name,
        gpu=cfg.model.vllm_gpu,
        gpu_memory_utilization=cfg.model.vllm_gpu_memory_utilization,
        seed=cfg.training.seed,
    )
    server.start()
    server.init_weight_sync(cfg.model.policy_device)

    # TODO: impl shufflign data, not doing it since its just 1 epoch atm


    n_skipped_total = 0
    n_skipped_in_a_row = 0
    stopped_early = False

    for i in range(cfg.training.num_rollout_steps):
        t0 = time.time()

        # sync weights
        server.sync_policy_weights(policy)

        t_sync = time.time() - t0


        # sample prompts
        n_prompts = cfg.n_prompts_per_rollout_batch
        prompts = train_prompts[i*n_prompts:(i+1)*n_prompts]
        repeated_prompts = [p for p in prompts for _ in range(cfg.training.group_size)]
        ground_truths = train_gts[i*n_prompts:(i+1)*n_prompts]
        repeated_ground_truths = [p for p in ground_truths for _ in range(cfg.training.group_size)]
        # stride by group_size to keep every sample's seed unique across steps.
        sampling_params = make_sampling_params(
            cfg,
            n=cfg.training.group_size,
            seed=cfg.training.seed * 1_000_000 + i * cfg.training.group_size,
        )

        # generate rollouts
        completions = server.generate_completions(
            prompts=prompts,
            sampling_params=sampling_params,
            batch_size=cfg.training.rollout_batch_size,
        )
        responses = [c.text for c in completions]

        t_gen = time.time() - t0 - t_sync

        # grpo train step
        loss, metadata = grpo.grpo_train_step(
            model=policy,
            tokenizer=tokenizer,
            optimizer=optimizer,
            gradient_accumulation_steps=cfg.training.gradient_accumulation_steps,
            max_grad_norm=cfg.training.max_grad_norm,
            reward_fn=reward_fn,
            repeated_prompts=repeated_prompts,
            rollout_responses=responses,
            repeated_ground_truths=repeated_ground_truths,
            group_size=cfg.training.group_size,
            baseline=cfg.grpo.baseline,
            advantage_eps=cfg.grpo.advantage_eps,
            advantage_normalizer=cfg.grpo.advantage_normalizer,
            importance_reweighting_method=cfg.grpo.importance_reweighting_method,
            old_log_probs=None, # TODO: figure this out
            cliprange=cfg.grpo.cliprange,
            loss_normalization=cfg.grpo.loss_normalization,
            normalization_constant=cfg.grpo.normalization_constant,
        )

        t_train = time.time() - t0 - t_gen - t_sync

        # grpo_train_step skips optimizer.step() when grad_norm is non-finite
        grad_norm = float(metadata["grad_norm"])
        skipped = not math.isfinite(grad_norm)
        if skipped:
            n_skipped_total += 1
            n_skipped_in_a_row += 1
            print(f"WARNING step {i}: non-finite grad_norm={grad_norm}, loss={loss.item()}; "
                  f"skipped optimizer step ({n_skipped_in_a_row} in a row, {n_skipped_total} total)",
                  flush=True)
        else:
            n_skipped_in_a_row = 0

        # log metrics
        log = {
            "train/loss": loss.item(),
            "train/grad_norm": float(metadata["grad_norm"]),
            "train/token_entropy": metadata["token_entropy"],
            # reward, format_reward
            **{f"train/{k}": v for k, v in metadata["train_rewards"].items()}, 
            "train/mean_response_len": sum(len(c.token_ids) for c in completions) / len(completions),
            "train/skipped_step": int(skipped),
            "train/n_skipped_total": n_skipped_total,
            "time/sync_s": t_sync,
            "time/generate_s": t_gen,
            "time/train_s": t_train,
        }
        train_reward_dicts = [reward_fn(r, gt) for r, gt in zip(responses, repeated_ground_truths)]
        train_rewards = [d["reward"] for d in train_reward_dicts]
        log.update({
            f"train/{k}": v
            for k, v in group_stats(responses, train_rewards, cfg.training.group_size).items()
        })

        is_last_step = i == cfg.training.num_rollout_steps - 1
        log_rollouts_now = i % cfg.eval.log_rollouts_every == 0 or is_last_step
        if log_rollouts_now:
            log.update(log_rollouts(
                run, run_dir, i, "train",
                repeated_prompts, completions, repeated_ground_truths, train_reward_dicts,
                cfg.eval.n_rollouts_to_log,
            ))


        if i % cfg.eval.eval_every == 0 or i == cfg.training.num_rollout_steps - 1:
            val_sampling_params = make_sampling_params(cfg, n=1, seed=cfg.training.seed)
            val_completions = server.generate_completions(val_prompts, val_sampling_params)
            rewards = [reward_fn(c.text, gt) for c, gt in zip(val_completions, val_gts)]
            n_val = len(rewards)
            avg_fmt_rwd = sum(r["format_reward"] for r in rewards) / n_val
            avg_ans_rwd = sum(r["answer_reward"] for r in rewards) / n_val
            avg_rwd = sum(r["reward"] for r in rewards) / n_val
            log.update({
                "val/format_reward": avg_fmt_rwd,
                "val/answer_reward": avg_ans_rwd,
                "val/reward": avg_rwd,
            })
            if log_rollouts_now:
                log.update(log_rollouts(
                    run, run_dir, i, "val",
                    val_prompts, val_completions, val_gts, rewards,
                    cfg.eval.n_rollouts_to_log,
                ))

        if run is not None:
            run.log(log, step=i)
        # also log it normally
        print(f"step {i}: " + " ".join(f"{k}={v:.4g}" for k, v in log.items() if isinstance(v, (int, float))), flush=True)

        if n_skipped_in_a_row >= cfg.training.max_consecutive_skips:
            print(f"STOPPING at step {i}: {n_skipped_in_a_row} consecutive non-finite steps "
                  f"(max_consecutive_skips={cfg.training.max_consecutive_skips}). "
                  f"Weights are from the last good step.", flush=True)
            stopped_early = True
            break



    server.stop()

    final_dir = run_dir / "final_model"
    policy.save_pretrained(final_dir)
    tokenizer.save_pretrained(final_dir)
    print(f"Saved final model to {final_dir}", flush=True)

    if run is not None:
        run.summary["stopped_early"] = stopped_early
        run.summary["n_skipped_total"] = n_skipped_total
        run.finish()


if __name__ == "__main__":
    main()
