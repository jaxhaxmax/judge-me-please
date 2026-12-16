import os
import torch
from datasets import concatenate_datasets, load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import DistillationConfig

from src.pg_opd_trainer import PGOPDTrainer

MATH_SUBJECTS = [
    "algebra",
    "counting_and_probability",
    "geometry",
    "intermediate_algebra",
    "number_theory",
    "prealgebra",
    "precalculus",
]
MATH_LEVELS = {"Level 3", "Level 4", "Level 5"}


def _format_prompt(row: dict) -> dict:
    return {
        "prompt": [
            {
                "role": "user",
                "content": (
                    f"{row['problem']}\n\n"
                    "Put your final answer within \\boxed{}."
                ),
            }
        ]
    }


def load_mixed_math_dataset(total_samples: int = 4000, seed: int = 42):
    """50/50 blend of DeepScaleR (hard competition) + MATH Level 3-5 train split."""
    n_each = total_samples // 2

    # 1. DeepScaleR (AIME 1984-2023, AMC, Omni-MATH; zero AIME24/25 overlap)
    ds_deep = load_dataset("agentica-org/DeepScaleR-Preview-Dataset", split="train")
    ds_deep = ds_deep.shuffle(seed=seed).select(range(min(n_each, len(ds_deep))))
    ds_deep = ds_deep.map(_format_prompt, remove_columns=ds_deep.column_names)

    # 2. MATH Level 3-5 official train split (zero MATH-500 test overlap)
    math_parts = [
        load_dataset("EleutherAI/hendrycks_math", subj, split="train")
        for subj in MATH_SUBJECTS
    ]
    ds_math = concatenate_datasets(math_parts)
    ds_math = ds_math.filter(lambda row: row["level"] in MATH_LEVELS)
    ds_math = ds_math.shuffle(seed=seed).select(range(min(n_each, len(ds_math))))
    ds_math = ds_math.map(_format_prompt, remove_columns=ds_math.column_names)

    mixed = concatenate_datasets([ds_deep, ds_math]).shuffle(seed=seed)
    print(
        f"Loaded mixed dataset: DeepScaleR={len(ds_deep)}, "
        f"MATH L3-5={len(ds_math)}, total={len(mixed)}"
    )
    return mixed


def run_track_a(
    student_model: str = "Qwen/Qwen3-1.7B",
    teacher_model: str = "Qwen/Qwen3-14B",
    output_dir: str = "/vol/checkpoints/track_a_v2_1.7b_from_14b",
    max_steps: int = 80,
    max_completion_length: int = 4096,
    learning_rate: float = 2e-5,
    save_steps: int = 20,
    seed: int = 42,
):
    train_ds = load_mixed_math_dataset(total_samples=4000, seed=seed)

    tokenizer = AutoTokenizer.from_pretrained(student_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    peft_config = LoraConfig(
        r=32,
        lora_alpha=64,
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )

    config = DistillationConfig(
        output_dir=output_dir,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=16,  # effective batch = 32 rollouts/step
        max_steps=max_steps,
        learning_rate=learning_rate,
        lr_scheduler_type="cosine",
        warmup_steps=max(1, int(0.1 * max_steps)),
        max_grad_norm=1.0,
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        max_completion_length=max_completion_length,
        temperature=0.6,
        top_p=0.95,
        top_k=20,
        use_vllm=True,
        vllm_mode="colocate",
        vllm_gpu_memory_utilization=0.25,
        logging_steps=1,
        save_steps=save_steps,
        save_total_limit=5,
        report_to="wandb" if os.environ.get("WANDB_API_KEY") else "none",
        run_name="track_a_v2_qwen3_1.7b_from_14b",
        seed=seed,
    )

    student = AutoModelForCausalLM.from_pretrained(
        student_model,
        torch_dtype=torch.bfloat16,
    )
    teacher = AutoModelForCausalLM.from_pretrained(
        teacher_model,
        torch_dtype=torch.bfloat16,
    )

    trainer = PGOPDTrainer(
        model=student,
        teacher_model=teacher,
        args=config,
        train_dataset=train_ds,
        processing_class=tokenizer,
        peft_config=peft_config,
    )

    trainer.train()
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    print(f"Track A v2 training complete. Final adapter saved to {output_dir}")
