"""Generate GSM8K responses from a base model under different prompts (prompting_baselines).

Usage:
    uv run python scripts/evaluate_prompting_baselines.py --prompt r1_zero
    uv run python scripts/evaluate_prompting_baselines.py --prompt question_only --limit 20
"""

import argparse
import json
from pathlib import Path

from cs336_alignment.vllm_utils import VLLMServer
from cs336_alignment.drgrpo_grader import r1_zero_reward_fn, question_only_reward_fn

PROMPT_FILES = {
    "question_only": "cs336_alignment/prompts/question_only.prompt",
    "r1_zero": "cs336_alignment/prompts/r1_zero.prompt",
    "r1_zero_three_shot": "cs336_alignment/prompts/r1_zero_three_shot_gsm8k.prompt",
}


def load_jsonl(path: str) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]

def extract_ans(answer: str) -> str: 
    res = answer.split("####")
    return res[-1].strip()


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", default="allenai/OLMo-2-0425-1B")
    parser.add_argument("--prompt", choices=PROMPT_FILES, default="r1_zero")
    parser.add_argument("--data-path", default="data/gsm8k/test.jsonl")
    parser.add_argument("--output-dir", default="outputs/prompting_baselines")
    parser.add_argument("--limit", type=int, default=None, help="Only use the first N examples (for quick tests).")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    return parser


def main() -> None:
    args = make_parser().parse_args()

    examples = load_jsonl(args.data_path)
    if args.limit is not None:
        examples = examples[: args.limit]
    print(f"Loaded {len(examples)} examples from {args.data_path}")

    template = Path(PROMPT_FILES[args.prompt]).read_text()
    prompts = [template.format(question=ex["question"]) for ex in examples]

    # Generation hyperparameters from handout section 3.4.
    sampling_params = {
        "temperature": 1.0, 
        "top_p": 1.0, 
        "max_tokens": 512,
        "n": 1,
        "seed": args.seed,
    }
    if args.prompt != "question_only":
        sampling_params["stop"] = ["</answer>"]
        sampling_params["include_stop_str_in_output"] = True

    server = VLLMServer(model_id=args.model_id, gpu=args.gpu, seed=args.seed)
    server.start()
    try:
        completions = server.generate_completions(prompts, sampling_params)
    finally:
        server.stop()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{args.prompt}.jsonl"
    both_correct = 0
    format_correct = 0
    none_correct = 0
    reward_fn = question_only_reward_fn if args.prompt == "question_only" else r1_zero_reward_fn
    with open(output_path, "w") as f:
        for ex, prompt, completion in zip(examples, prompts, completions):
            result = reward_fn(completion.text, extract_ans(ex["answer"]))
            if result["format_reward"]:
                if result["answer_reward"]:
                    both_correct += 1
                else:
                    format_correct += 1
            else:
                none_correct += 1
            record = {
                "question": ex["question"],
                "answer": ex["answer"],
                "prompt": prompt,
                "response": completion.text,
                "finish_reason": completion.finish_reason,
                "grade_answer": result["answer_reward"],
                "grade_format": result["format_reward"],
            }
            f.write(json.dumps(record) + "\n")
    print(f"Wrote {len(completions)} responses to {output_path}")

    n = len(completions)
    summary = {
        "prompt": args.prompt,
        "model_id": args.model_id,
        "n": n,
        "accuracy": both_correct / n,
        "format_1_answer_1": both_correct,
        "format_1_answer_0": format_correct,
        "format_0_answer_0": none_correct,
        "seed": args.seed,
    }
    summary_path = output_dir / f"{args.prompt}_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[{args.prompt}] {json.dumps(summary)}", flush=True)
    print(f"Wrote summary to {summary_path}", flush=True)


if __name__ == "__main__":
    main()
