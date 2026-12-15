import os
import torch
from datasets import Dataset
from peft import LoraConfig
from trl import DistillationConfig
from src.pg_opd_trainer import PGOPDTrainer


def run_smoke_test(output_dir: str = "/vol/checkpoints/smoke_1prompt"):
    # Single calculus limit prompt repeated across 20 steps (Track A 1-prompt sanity check)
    prompt = [
        {
            "role": "user",
            "content": (
                "Compute the exact value of the limit:\n"
                "lim_{x -> 0} (sin(3x) - 3x) / x^3\n"
                "Show your step-by-step reasoning and put your final answer in \\boxed{}."
            ),
        }
    ]
    dataset = Dataset.from_list([{"prompt": prompt} for _ in range(160)])

    peft_config = LoraConfig(
        r=32,
        lora_alpha=64,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM",
    )

    args = DistillationConfig(
        output_dir=output_dir,
        max_steps=20,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=2,
        learning_rate=2e-5,
        bf16=True,
        logging_steps=1,
        save_steps=20,
        max_completion_length=512,
        use_vllm=True,
        vllm_mode="colocate",
        vllm_gpu_memory_utilization=0.30,
        model_init_kwargs={"torch_dtype": torch.bfloat16},
        teacher_model_init_kwargs={"torch_dtype": torch.bfloat16},
        report_to="wandb" if os.environ.get("WANDB_API_KEY") else "none",
    )

    trainer = PGOPDTrainer(
        model="Qwen/Qwen3-1.7B-Base",
        teacher_model="Qwen/Qwen3-4B",
        args=args,
        train_dataset=dataset,
        peft_config=peft_config,
    )
    trainer.train()
    trainer.save_model(output_dir)
    print(f"Smoke test complete. Checkpoint saved to {output_dir}")