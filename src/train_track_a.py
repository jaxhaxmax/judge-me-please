import os
import subprocess
import time
import urllib.error
import urllib.request
from typing import Callable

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
    from datasets import concatenate_datasets, load_dataset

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
        f"MATH L3-5={len(ds_math)}, total={len(mixed)}",
        flush=True,
    )
    return mixed


def _tail_file(path: str, max_lines: int = 80) -> str:
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            lines = f.readlines()
        return "".join(lines[-max_lines:])
    except OSError:
        return "<log file unavailable>"


def _start_vllm_server(
    model_name: str,
    host: str = "127.0.0.1",
    port: int = 8000,
    max_model_len: int = 14336,
    gpu_memory_utilization: float = 0.85,
    gpu_id: str = "0",
    log_path: str = "/tmp/vllm_server.log",
    startup_timeout_s: int = 600,
) -> tuple[subprocess.Popen, object]:
    """Launch `trl vllm-serve` pinned to `gpu_id` and block until /health/ is ready."""
    server_env = os.environ.copy()
    server_env["CUDA_VISIBLE_DEVICES"] = gpu_id

    cmd = [
        "trl",
        "vllm-serve",
        "--model",
        model_name,
        "--host",
        host,
        "--port",
        str(port),
        "--max_model_len",
        str(max_model_len),
        "--gpu_memory_utilization",
        str(gpu_memory_utilization),
    ]
    print(f"Starting vLLM server on GPU {gpu_id}: {' '.join(cmd)}", flush=True)
    log_file = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(
        cmd,
        env=server_env,
        stdout=log_file,
        stderr=subprocess.STDOUT,
    )

    health_urls = [
        f"http://{host}:{port}/health/",
        f"http://{host}:{port}/health",
    ]
    deadline = time.monotonic() + startup_timeout_s
    start_t = time.monotonic()

    while time.monotonic() < deadline:
        ret = proc.poll()
        if ret is not None:
            log_file.flush()
            tail = _tail_file(log_path)
            log_file.close()
            raise RuntimeError(
                f"vLLM server exited early with code {ret}.\n"
                f"--- vLLM server log tail ---\n{tail}"
            )

        for url in health_urls:
            try:
                with urllib.request.urlopen(url, timeout=2) as resp:
                    if resp.status == 200:
                        elapsed = time.monotonic() - start_t
                        print(
                            f"vLLM server ready at {url} in {elapsed:.1f}s (pid={proc.pid})",
                            flush=True,
                        )
                        return proc, log_file
            except (urllib.error.URLError, TimeoutError, ConnectionError):
                pass

        time.sleep(2.0)

    proc.terminate()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()
    log_file.flush()
    tail = _tail_file(log_path)
    log_file.close()
    raise TimeoutError(
        f"vLLM server did not become healthy within {startup_timeout_s}s.\n"
        f"--- vLLM server log tail ---\n{tail}"
    )


def _stop_vllm_server(proc: subprocess.Popen | None, log_file) -> None:
    if proc is not None and proc.poll() is None:
        print(f"Stopping vLLM server (pid={proc.pid})...", flush=True)
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            print("vLLM server did not exit cleanly; killing.", flush=True)
            proc.kill()
            proc.wait(timeout=5)
    if log_file is not None:
        try:
            log_file.close()
        except OSError:
            pass


def run_track_a(
    student_model: str = "Qwen/Qwen3-1.7B",
    teacher_model: str = "Qwen/Qwen3-14B",
    output_dir: str = "/vol/checkpoints/track_a_v3_1.7b_from_14b",
    max_steps: int = 60,
    max_completion_length: int = 12288,
    learning_rate: float = 2e-5,
    save_steps: int = 10,
    seed: int = 42,
    vllm_host: str = "127.0.0.1",
    vllm_port: int = 8000,
    vllm_max_model_len: int = 14336,
    vllm_gpu_memory_utilization: float = 0.85,
    on_save: Callable[[], None] | None = None,
):
    # 1. Start dedicated vLLM server on physical GPU 0 BEFORE importing torch in this process
    vllm_proc, vllm_log = _start_vllm_server(
        model_name=student_model,
        host=vllm_host,
        port=vllm_port,
        max_model_len=vllm_max_model_len,
        gpu_memory_utilization=vllm_gpu_memory_utilization,
        gpu_id="0",
    )

    try:
        # 2. Pin the entire PyTorch training process to physical GPU 1 (logical cuda:0)
        os.environ["CUDA_VISIBLE_DEVICES"] = "1"

        import torch
        from peft import LoraConfig
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            TrainerCallback,
        )
        from transformers.trainer_utils import get_last_checkpoint
        from trl import DistillationConfig

        from src.pg_opd_trainer import PGOPDTrainer

        class VolumeCommitCallback(TrainerCallback):
            def __init__(self, commit_fn: Callable[[], None]):
                self.commit_fn = commit_fn

            def on_save(self, args, state, control, **kwargs):
                print(
                    f"[VolumeCommitCallback] Committing volume at step {state.global_step}...",
                    flush=True,
                )
                self.commit_fn()

        n_gpus = torch.cuda.device_count()
        gpu_name = torch.cuda.get_device_name(0) if n_gpus > 0 else "none"
        print(
            f"Trainer process pinned to physical GPU 1 "
            f"(visible count={n_gpus}, device={gpu_name})",
            flush=True,
        )
        if n_gpus != 1:
            raise RuntimeError(
                f"Expected exactly 1 visible GPU for trainer (physical GPU 1), got {n_gpus}"
            )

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
            per_device_train_batch_size=1,
            gradient_accumulation_steps=32,  # effective batch = 32 rollouts/step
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
            vllm_mode="server",
            vllm_server_host=vllm_host,
            vllm_server_port=vllm_port,
            logging_steps=1,
            save_steps=save_steps,
            save_total_limit=6,
            report_to="wandb" if os.environ.get("WANDB_API_KEY") else "none",
            run_name="track_a_v3_qwen3_1.7b_from_14b",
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

        callbacks = [VolumeCommitCallback(on_save)] if on_save is not None else []

        trainer = PGOPDTrainer(
            model=student,
            teacher_model=teacher,
            args=config,
            train_dataset=train_ds,
            processing_class=tokenizer,
            peft_config=peft_config,
            callbacks=callbacks,
        )

        last_ckpt = get_last_checkpoint(output_dir) if os.path.isdir(output_dir) else None
        if last_ckpt:
            print(f"Auto-resuming from checkpoint: {last_ckpt}", flush=True)
        else:
            print(
                f"Starting fresh Track A v3 run from Step 0 -> {output_dir}",
                flush=True,
            )

        trainer.train(resume_from_checkpoint=last_ckpt)
        trainer.save_model(output_dir)
        tokenizer.save_pretrained(output_dir)
        print(
            f"Track A v3 training complete. Final adapter saved to {output_dir}",
            flush=True,
        )
    finally:
        _stop_vllm_server(vllm_proc, vllm_log)
