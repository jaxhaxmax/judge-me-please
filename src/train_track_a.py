import os
import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import DistillationConfig

from src.pg_opd_trainer import PGOPDTrainer


def run_track_a(
    student_model: str = "Qwen/Qwen3-1.7B",
    teacher_model: str = "Qwen/Qwen3-14B",
    output_dir: str = "/vol/checkpoints/track_a_1.7b_from_14b",
    max_steps: int = 100,
    max_completion_length: int = 2048,
    learning_rate: float = 5e-5,
    seed: int = 42,
):
    # AIME-level competition math prompts (AIME 1984-2023, AMC, Omni-MATH; no AIME24/25)
    raw_ds = load_dataset("agentica-org/DeepScaleR-Preview-Dataset", split="train")
    raw_ds = raw_ds.shuffle(seed=seed).select(range(min(4000, len(raw_ds))))

    train_ds = raw_ds.map(
        lambda row: {
            "prompt": [
                {
                    "role": "user",
                    "content": (
                        f"{row['problem']}\n\n"
                        "Put your final answer within \\boxed{}."
                    ),
                }
            ]
        },
        remove_columns=raw_ds.column_names,
    )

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
        per_device_train_batch_size=4,
        gradient_accumulation_steps=8,  # effective batch = 32 rollouts/step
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
        save_steps=50,
        save_total_limit=3,
        report_to="wandb" if os.environ.get("WANDB_API_KEY") else "none",
        run_name="track_a_qwen3_1.7b_from_14b",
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
    print(f"Track A training complete. Final adapter saved to {output_dir}")