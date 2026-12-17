import modal

app = modal.App("judge-me-please-opd")

vol = modal.Volume.from_name("opd-cache", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch",
        "transformers",
        "datasets",
        "accelerate",
        "peft",
        "trl[vllm]",
        "wandb",
        "math-verify",
    )
    .env(
        {
            "HF_HOME": "/vol/hf_cache",
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
    .add_local_dir("src", remote_path="/root/src")
    .add_local_dir("eval", remote_path="/root/eval")
)


@app.function(
    image=image,
    gpu="A100-80GB",
    volumes={"/vol": vol},
    secrets=[
        modal.Secret.from_name("huggingface-secret"),
        modal.Secret.from_name("wandb-secret"),
    ],
    timeout=3600,
)
def smoke_test():
    import sys

    sys.path.insert(0, "/root")
    from src.train_smoke import run_smoke_test

    run_smoke_test()
    vol.commit()


@app.function(
    image=image,
    gpu="A100-80GB:2",
    volumes={"/vol": vol},
    secrets=[
        modal.Secret.from_name("huggingface-secret"),
        modal.Secret.from_name("wandb-secret"),
    ],
    timeout=6 * 3600,
    retries=modal.Retries(max_retries=3, initial_delay=0.0),
    single_use_containers=True,
)
def train_track_a(
    max_steps: int = 60,
    max_completion_length: int = 12288,
    learning_rate: float = 2e-5,
    save_steps: int = 10,
    output_dir: str = "/vol/checkpoints/track_a_v3_1.7b_from_14b",
):
    import sys

    sys.path.insert(0, "/root")
    vol.reload()
    from src.train_track_a import run_track_a

    run_track_a(
        output_dir=output_dir,
        max_steps=max_steps,
        max_completion_length=max_completion_length,
        learning_rate=learning_rate,
        save_steps=save_steps,
        on_save=vol.commit,
    )
    vol.commit()


@app.function(
    image=image,
    gpu="A100-80GB:2",
    volumes={"/vol": vol},
    secrets=[
        modal.Secret.from_name("huggingface-secret"),
        modal.Secret.from_name("wandb-secret"),
    ],
    timeout=6 * 3600,
    retries=modal.Retries(max_retries=3, initial_delay=0.0),
    single_use_containers=True,
)
def train_one_prompt(
    max_steps: int = 30,
    max_completion_length: int = 12288,
    learning_rate: float = 2e-5,
    save_steps: int = 10,
    output_dir: str = "/vol/checkpoints/one_prompt_1.7b_from_14b",
    prompt_text: str = "",
):
    import sys

    sys.path.insert(0, "/root")
    vol.reload()
    from src.train_one_prompt import run_one_prompt

    run_one_prompt(
        output_dir=output_dir,
        prompt_text=prompt_text or None,
        max_steps=max_steps,
        max_completion_length=max_completion_length,
        learning_rate=learning_rate,
        save_steps=save_steps,
        on_save=vol.commit,
    )
    vol.commit()


@app.function(
    image=image,
    gpu="A100-80GB",
    volumes={"/vol": vol},
    secrets=[
        modal.Secret.from_name("huggingface-secret"),
        modal.Secret.from_name("wandb-secret"),
    ],
    timeout=14400,
)
def eval_model(
    model_name: str,
    tag: str,
    benchmark: str = "aime",
    lora_path: str = "",
    max_tokens: int = 24576,
    max_model_len: int = 32768,
    n_samples: int = 4,
    enable_thinking: bool = True,
    limit: int = 0,
):
    import sys

    sys.path.insert(0, "/root")
    from eval.eval_math import run_math_eval

    res = run_math_eval(
        model_name=model_name,
        tag=tag,
        benchmark=benchmark,
        lora_path=lora_path or None,
        max_tokens=max_tokens,
        max_model_len=max_model_len,
        n_samples=n_samples,
        enable_thinking=enable_thinking,
        limit=limit if limit > 0 else None,
    )
    vol.commit()
    return res


@app.local_entrypoint()
def main(
    mode: str = "eval_baselines",
    model_name: str = "Qwen/Qwen3-1.7B",
    tag: str = "aime_think_qwen3_1.7b",
    benchmark: str = "aime",
    lora_path: str = "",
    max_tokens: int = 24576,
    max_model_len: int = 32768,
    n_samples: int = 4,
    enable_thinking: bool = True,
    limit: int = 0,
    max_steps: int = 60,
    max_completion_length: int = 12288,
    learning_rate: float = 2e-5,
    save_steps: int = 10,
    output_dir: str = "/vol/checkpoints/track_a_v3_1.7b_from_14b",
    spawn: bool = False,
    prompt_text: str = "",
):
    if mode == "smoke":
        smoke_test.remote()
    elif mode == "train_track_a":
        if spawn:
            call = train_track_a.spawn(
                max_steps=max_steps,
                max_completion_length=max_completion_length,
                learning_rate=learning_rate,
                save_steps=save_steps,
                output_dir=output_dir,
            )
            print(f"Spawned train_track_a (call_id={call.object_id}). Exiting local client.")
        else:
            train_track_a.remote(
                max_steps=max_steps,
                max_completion_length=max_completion_length,
                learning_rate=learning_rate,
                save_steps=save_steps,
                output_dir=output_dir,
            )
    elif mode == "eval":
        if spawn:
            call = eval_model.spawn(
                model_name=model_name,
                tag=tag,
                benchmark=benchmark,
                lora_path=lora_path,
                max_tokens=max_tokens,
                max_model_len=max_model_len,
                n_samples=n_samples,
                enable_thinking=enable_thinking,
                limit=limit,
            )
            print(f"Spawned eval_model (call_id={call.object_id}). Exiting local client.")
        else:
            eval_model.remote(
                model_name=model_name,
                tag=tag,
                benchmark=benchmark,
                lora_path=lora_path,
                max_tokens=max_tokens,
                max_model_len=max_model_len,
                n_samples=n_samples,
                enable_thinking=enable_thinking,
                limit=limit,
            )
    elif mode == "eval_baselines":
        f_student = eval_model.spawn(
            model_name="Qwen/Qwen3-1.7B",
            tag="aime_think_baseline_qwen3_1.7b",
            benchmark=benchmark,
            max_tokens=max_tokens,
            max_model_len=max_model_len,
            n_samples=n_samples,
            enable_thinking=enable_thinking,
            limit=limit,
        )
        f_teacher = eval_model.spawn(
            model_name="Qwen/Qwen3-14B",
            tag="aime_think_baseline_qwen3_14b",
            benchmark=benchmark,
            max_tokens=max_tokens,
            max_model_len=max_model_len,
            n_samples=n_samples,
            enable_thinking=enable_thinking,
            limit=limit,
        )
        print("Student (1.7B):", f_student.get())
        print("Teacher (14B):", f_teacher.get())
    elif mode == "train_one_prompt":
        import sys

        has_max_steps_flag = any(
            arg == "--max-steps" or arg.startswith("--max-steps=")
            for arg in sys.argv
        )
        has_output_dir_flag = any(
            arg == "--output-dir" or arg.startswith("--output-dir=")
            for arg in sys.argv
        )
        op_max_steps = max_steps if has_max_steps_flag else 30
        op_output_dir = (
            output_dir
            if has_output_dir_flag
            else "/vol/checkpoints/one_prompt_1.7b_from_14b"
        )
        if spawn:
            call = train_one_prompt.spawn(
                max_steps=op_max_steps,
                max_completion_length=max_completion_length,
                learning_rate=learning_rate,
                save_steps=save_steps,
                output_dir=op_output_dir,
                prompt_text=prompt_text,
            )
            print(
                f"Spawned train_one_prompt (call_id={call.object_id}). Exiting local client."
            )
        else:
            train_one_prompt.remote(
                max_steps=op_max_steps,
                max_completion_length=max_completion_length,
                learning_rate=learning_rate,
                save_steps=save_steps,
                output_dir=op_output_dir,
                prompt_text=prompt_text,
            )