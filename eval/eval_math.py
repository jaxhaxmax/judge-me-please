import json
import os
import re
from collections import defaultdict
from pathlib import Path

from datasets import concatenate_datasets, load_dataset
from latex2sympy2_extended import NormalizationConfig
from math_verify import LatexExtractionConfig, parse, verify
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest


def extract_last_boxed(text: str) -> str | None:
    """Extract the content of the last \\boxed{...} block in a completion."""
    idx = text.rfind("\\boxed{")
    if idx == -1:
        return None
    depth = 0
    start = idx + len("\\boxed{")
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            if depth == 0:
                return text[start:i]
            depth -= 1
    return None


def strip_thinking(text: str) -> tuple[str, bool]:
    """Return (final_response, finished_thinking) after </think>."""
    if "</think>" in text:
        return text.split("</think>", 1)[1].strip(), True
    if "<think>" in text:
        return "", False
    return text.strip(), True


def score_prediction(gold_str: str, response: str) -> tuple[bool, bool, str | None]:
    """Return (is_correct, has_boxed, extracted_str) using math-verify."""
    boxed = extract_last_boxed(response)
    has_boxed = boxed is not None
    if not response:
        return False, False, None

    gold_parsed = parse(f"\\boxed{{{gold_str.strip()}}}")
    pred_config = [
        LatexExtractionConfig(
            normalization_config=NormalizationConfig(
                basic_latex=True,
                units=True,
                malformed_operators=False,
                nits=False,
                boxed="all",
                equations=False,
            ),
            boxed_match_priority=0,
            try_extract_without_anchor=False,
        )
    ]
    pred_parsed = parse(response, extraction_config=pred_config)
    is_correct = bool(gold_parsed and pred_parsed and verify(gold_parsed, pred_parsed))
    return is_correct, has_boxed, boxed


def load_eval_dataset(benchmark: str):
    if benchmark == "aime":
        ds24 = load_dataset("math-ai/aime24", split="test")
        ds24 = ds24.map(
            lambda x: {
                "problem": x["problem"],
                "answer": (extract_last_boxed(x["solution"]) or x["solution"]).strip(),
                "source": "aime24",
            },
            remove_columns=ds24.column_names,
        )
        ds25 = load_dataset("math-ai/aime25", split="test")
        ds25 = ds25.map(
            lambda x: {
                "problem": x["problem"],
                "answer": str(x["answer"]).strip(),
                "source": "aime25",
            },
            remove_columns=ds25.column_names,
        )
        return concatenate_datasets([ds24, ds25])
    if benchmark == "aime24":
        ds24 = load_dataset("math-ai/aime24", split="test")
        return ds24.map(
            lambda x: {
                "problem": x["problem"],
                "answer": (extract_last_boxed(x["solution"]) or x["solution"]).strip(),
                "source": "aime24",
            },
            remove_columns=ds24.column_names,
        )
    if benchmark == "math500":
        return load_dataset("HuggingFaceH4/MATH-500", split="test").map(
            lambda x: {"source": f"level_{x['level']}"}
        )
    raise ValueError(f"Unsupported benchmark: {benchmark}")


def run_math_eval(
    model_name: str,
    tag: str,
    benchmark: str = "aime24",
    lora_path: str | None = None,
    max_tokens: int = 16384,
    max_model_len: int = 18432,
    n_samples: int = 2,
    enable_thinking: bool = True,
    limit: int | None = None,
    output_dir: str = "/vol/evals",
) -> dict:
    ds = load_eval_dataset(benchmark)
    if limit is not None:
        ds = ds.select(range(min(limit, len(ds))))

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    prompts = []
    for row in ds:
        messages = [
            {
                "role": "user",
                "content": f"{row['problem']}\n\nPut your final answer within \\boxed{{}}.",
            }
        ]
        prompts.append(
            tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
            )
        )

    llm = LLM(
        model=model_name,
        dtype="bfloat16",
        enable_lora=bool(lora_path),
        max_lora_rank=64,
        max_model_len=max_model_len,
        gpu_memory_utilization=0.90,
    )
    sampling_params = SamplingParams(
        temperature=0.6 if enable_thinking or n_samples > 1 else 0.0,
        top_p=0.95 if enable_thinking or n_samples > 1 else 1.0,
        top_k=20 if enable_thinking else -1,
        n=n_samples,
        max_tokens=max_tokens,
    )
    lora_req = LoRARequest("opd_adapter", 1, lora_path) if lora_path else None

    outputs = llm.generate(prompts, sampling_params, lora_request=lora_req)

    total_problems = len(outputs)
    total_rollouts = total_problems * n_samples
    correct_rollouts = 0
    pass_at_k_count = 0
    boxed_count = 0
    clipped_count = 0
    finished_thinking_count = 0
    total_tokens = 0

    by_source = defaultdict(lambda: {"correct": 0, "total": 0})
    records = []

    for row, out in zip(ds, outputs):
        sample_results = []
        any_correct = False
        src = str(row.get("source", benchmark))

        for comp in out.outputs:
            text = comp.text
            num_tokens = len(comp.token_ids)
            clipped = comp.finish_reason == "length"

            final_text, finished_thinking = (
                strip_thinking(text) if enable_thinking else (text.strip(), True)
            )
            is_correct, has_boxed, extracted = score_prediction(row["answer"], final_text)

            correct_rollouts += int(is_correct)
            boxed_count += int(has_boxed)
            clipped_count += int(clipped)
            finished_thinking_count += int(finished_thinking)
            total_tokens += num_tokens
            any_correct = any_correct or is_correct

            by_source[src]["total"] += 1
            by_source[src]["correct"] += int(is_correct)

            sample_results.append(
                {
                    "extracted": extracted,
                    "correct": is_correct,
                    "has_boxed": has_boxed,
                    "finished_thinking": finished_thinking,
                    "tokens": num_tokens,
                    "clipped": clipped,
                    "final_response": final_text,
                    "raw_response": text,
                }
            )

        pass_at_k_count += int(any_correct)
        records.append(
            {
                "source": src,
                "problem": row["problem"],
                "gold": row["answer"],
                "any_correct": any_correct,
                "samples": sample_results,
            }
        )

    summary = {
        "tag": tag,
        "benchmark": benchmark,
        "model_name": model_name,
        "lora_path": lora_path,
        "enable_thinking": enable_thinking,
        "num_problems": total_problems,
        "n_samples": n_samples,
        "max_tokens": max_tokens,
        f"avg@{n_samples}": round(correct_rollouts / total_rollouts, 4),
        f"pass@{n_samples}": round(pass_at_k_count / total_problems, 4),
        "boxed_rate": round(boxed_count / total_rollouts, 4),
        "finished_thinking_rate": round(finished_thinking_count / total_rollouts, 4),
        "clipped_ratio": round(clipped_count / total_rollouts, 4),
        "mean_completion_tokens": round(total_tokens / total_rollouts, 1),
        "by_source": {
            k: round(v["correct"] / v["total"], 4)
            for k, v in sorted(by_source.items())
        },
    }

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    safe_tag = re.sub(r"[^a-zA-Z0-9_.-]+", "_", tag)

    (out_path / f"{safe_tag}_summary.json").write_text(json.dumps(summary, indent=2))
    with (out_path / f"{safe_tag}_details.jsonl").open("w") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")

    print("\n" + "=" * 60)
    print(f"EVAL SUMMARY [{tag}]")
    print("=" * 60)
    for k, v in summary.items():
        if not isinstance(v, dict):
            print(f"  {k}: {v}")
    print("  by_source:", summary["by_source"])
    print("=" * 60 + "\n")

    if os.environ.get("WANDB_API_KEY"):
        import wandb

        run = wandb.init(
            project=os.environ.get("WANDB_PROJECT", "judge-me-please"),
            name=f"eval-{safe_tag}",
            config=summary,
            reinit=True,
        )
        wandb.log(
            {
                f"eval/avg_at_{n_samples}": summary[f"avg@{n_samples}"],
                f"eval/pass_at_{n_samples}": summary[f"pass@{n_samples}"],
                "eval/boxed_rate": summary["boxed_rate"],
                "eval/finished_thinking_rate": summary["finished_thinking_rate"],
                "eval/clipped_ratio": summary["clipped_ratio"],
                "eval/mean_completion_tokens": summary["mean_completion_tokens"],
                **{f"eval/{k}": v for k, v in summary["by_source"].items()},
            }
        )
        run.finish()

    return summary