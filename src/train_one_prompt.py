import json
import os
import subprocess
import time
import urllib.error
import urllib.request
from typing import Callable

DEFAULT_PROMPT = (
    r"Evaluate the limit: $\lim_{x \to \infty} \sqrt{x} "
    r"\left(\sqrt[3]{x+1} - \sqrt[3]{x-1}\right)$"
)


def _format_prompt_messages(prompt_text: str) -> list[dict]:
    """Exact same chat-message wrapper as src/train_track_a.py."""
    return [
        {
            "role": "user",
            "content": (
                f"{prompt_text}\n\n"
                "Put your final answer within \\boxed{}."
            ),
        }
    ]


def build_single_prompt_dataset(
    prompt_text: str,
    max_steps: int,
    per_device_train_batch_size: int,
    gradient_accumulation_steps: int,
):
    """Repeat the single formatted prompt enough times to cover all steps."""
    from datasets import Dataset

    num_rows = (
        (max_steps + 1)
        * per_device_train_batch_size
        * gradient_accumulation_steps
    )
    messages = _format_prompt_messages(prompt_text)
    ds = Dataset.from_dict({"prompt": [messages] * num_rows})
    print(
        f"Built single-prompt dataset: {num_rows} repeated rows "
        f"(steps={max_steps}, batch={per_device_train_batch_size}, "
        f"grad_accum={gradient_accumulation_steps})",
        flush=True,
    )
    return ds, messages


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
    log_path: str = "/tmp/vllm_server_one_prompt.log",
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


def run_one_prompt(
    student_model: str = "Qwen/Qwen3-1.7B",
    teacher_model: str = "Qwen/Qwen3-14B",
    output_dir: str = "/vol/checkpoints/one_prompt_1.7b_from_14b",
    prompt_text: str | None = None,
    max_steps: int = 30,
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
    raw_prompt = prompt_text if prompt_text else DEFAULT_PROMPT
    per_device_train_batch_size = 1
    gradient_accumulation_steps = 32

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

        class WandbPromptMetadataCallback(TrainerCallback):
            def __init__(self, single_prompt_text: str, formatted_prompt: str):
                self.single_prompt_text = single_prompt_text
                self.formatted_prompt = formatted_prompt
                self._logged = False

            def _try_log(self):
                if self._logged or not os.environ.get("WANDB_API_KEY"):
                    return
                try:
                    import wandb

                    if wandb.run is not None:
                        wandb.config.update(
                            {
                                "single_prompt_text": self.single_prompt_text,
                                "single_prompt_formatted": self.formatted_prompt,
                            },
                            allow_val_change=True,
                        )
                        self._logged = True
                        print(
                            "[WandbPromptMetadataCallback] Logged single_prompt_text to wandb.config",
                            flush=True,
                        )
                except Exception as exc:
                    print(
                        f"[WandbPromptMetadataCallback] Warning: {exc}",
                        flush=True,
                    )

            def on_train_begin(self, args, state, control, **kwargs):
                self._try_log()

            def on_log(self, args, state, control, **kwargs):
                self._try_log()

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

        train_ds, prompt_messages = build_single_prompt_dataset(
            prompt_text=raw_prompt,
            max_steps=max_steps,
            per_device_train_batch_size=per_device_train_batch_size,
            gradient_accumulation_steps=gradient_accumulation_steps,
        )

        tokenizer = AutoTokenizer.from_pretrained(student_model)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        rendered_prompt = tokenizer.apply_chat_template(
            prompt_messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,
        )

        print("=" * 72, flush=True)
        print("[One-Prompt OPD] Raw prompt:", flush=True)
        print(raw_prompt, flush=True)
        print("-" * 72, flush=True)
        print("[One-Prompt OPD] Formatted chat-template prompt:", flush=True)
        print(rendered_prompt, flush=True)
        print("=" * 72, flush=True)

        os.makedirs(output_dir, exist_ok=True)
        meta_path = os.path.join(output_dir, "one_prompt_meta.json")
        meta = {
            "experiment": "one_prompt_opd",
            "student_model": student_model,
            "teacher_model": teacher_model,
            "output_dir": output_dir,
            "raw_prompt": raw_prompt,
            "prompt_messages": prompt_messages,
            "formatted_prompt": rendered_prompt,
            "enable_thinking": True,
            "max_steps": max_steps,
            "save_steps": save_steps,
            "max_completion_length": max_completion_length,
            "per_device_train_batch_size": per_device_train_batch_size,
            "gradient_accumulation_steps": gradient_accumulation_steps,
            "effective_batch_size": per_device_train_batch_size
            * gradient_accumulation_steps,
            "learning_rate": learning_rate,
            "warmup_steps": max(1, int(0.1 * max_steps)),
            "temperature": 0.6,
            "top_p": 0.95,
            "top_k": 20,
            "lora_r": 32,
            "lora_alpha": 64,
            "seed": seed,
        }
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)
        print(f"Saved metadata to {meta_path}", flush=True)
        if on_save is not None:
            on_save()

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
            per_device_train_batch_size=per_device_train_batch_size,
            gradient_accumulation_steps=gradient_accumulation_steps,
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
            run_name="one_prompt_qwen3_1.7b_from_14b",
            seed=seed,
        )

        # Fresh base models in BF16 (never load any prior Track A checkpoint)
        student = AutoModelForCausalLM.from_pretrained(
            student_model,
            torch_dtype=torch.bfloat16,
        )
        teacher = AutoModelForCausalLM.from_pretrained(
            teacher_model,
            torch_dtype=torch.bfloat16,
        )

        callbacks = [WandbPromptMetadataCallback(raw_prompt, rendered_prompt)]
        if on_save is not None:
            callbacks.append(VolumeCommitCallback(on_save))

        trainer = PGOPDTrainer(
            model=student,
            teacher_model=teacher,
            args=config,
            train_dataset=train_ds,
            processing_class=tokenizer,
            peft_config=peft_config,
            callbacks=callbacks,
        )

        # Auto-resume ONLY within this one-prompt output_dir if preempted
        last_ckpt = (
            get_last_checkpoint(output_dir) if os.path.isdir(output_dir) else None
        )
        if last_ckpt:
            print(f"Auto-resuming one-prompt run from checkpoint: {last_ckpt}", flush=True)
        else:
            print(
                f"Starting fresh 1-prompt OPD run from Step 0 -> {output_dir}",
                flush=True,
            )

        trainer.train(resume_from_checkpoint=last_ckpt)
        trainer.save_model(output_dir)
        tokenizer.save_pretrained(output_dir)
        print(
            f"One-prompt OPD training complete. Final adapter saved to {output_dir}",
            flush=True,
        )
    finally:
        _stop_vllm_server(vllm_proc, vllm_log)
