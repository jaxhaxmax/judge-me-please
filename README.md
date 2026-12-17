# judge-me-please

distilling competition-math reasoning from `Qwen/Qwen3-14B` into `Qwen/Qwen3-1.7B` on Modal using Policy-Gradient On-Policy Distillation (`PG-OPD`), based on Thinking Machines' sampled-token reverse-KL formulation.

so basically instead of doing offline SFT on teacher outputs (where the student never sees its own mistakes) or full RL with sparse outcome rewards (where you only get 1 bit at the very end), we let the student roll out its own thinking traces via `vLLM`, have the frozen `14B` teacher score the exact tokens the student just sampled, and use the per-token reverse KL as a dense stop-gradient advantage:

$$A_t = -\big(\log \pi_\theta(y_t \mid x, y_{<t}) - \log \pi_{\text{teacher}}(y_t \mid x, y_{<t})\big).\text{detach()}$$

with policy-gradient loss $\mathcal{L} = -\mathbb{E}[A_t \log \pi_\theta(y_t \mid x, y_{<t})]$. this lives in `src/pg_opd_trainer.py` as `PGOPDTrainer` (subclassing TRL's `DistillationTrainer`). one quick note if you're staring at W&B: because $\log \pi_\theta < 0$, the raw `loss` is naturally negative, so `pg_opd/reverse_kl` (positive, trending downward) is the actual curve to watch.

## problems we hit along the way (and how we fixed them)

getting a clean baseline and training loop took a few detours, so keeping track of all the traps here:

first, our early smoke test (`Qwen3-1.7B-Base` <- `Qwen3-4B`) hit a Base-vs-Instruct chat-template mismatch and immediately collapsed into 2-token premature `EOS` outputs. switching both student and teacher to post-trained Qwen3 models in native thinking mode (`enable_thinking=True`) fixed the collapse completely. we also tried turning thinking off (`enable_thinking=False`), which sounded tempting for speed, except it crashed both `4B` and `14B` down to ~18–19% on AIME and saturated `MATH-500` (~82–84%), leaving basically no teacher–student gap to distill from.

second, we initially planned `Qwen3-4B` <- `Qwen3-14B`, but post-trained `Qwen3-4B` in thinking mode is already distilled pretty close to `14B` (only ~2–6 pts apart on AIME, which is right inside sampling noise on 30 problems). dropping the student to `Qwen/Qwen3-1.7B` opened up a clean +30 pt gap on AIME'24 (`36.7%` vs `66.7%` at 16K), rolls out way faster, and leaves comfortable VRAM headroom.

third, a couple Qwen3 thinking-mode quirks: greedy decoding (`temperature=0.0`) causes repetition loops when `enable_thinking=True`, so both training and eval use Qwen3's recommended sampler (`temperature=0.6`, `top_p=0.95`, `top_k=20`). also you have to treat `<think>...</think>` differently between training and eval — during training we keep thinking tokens intact coz distilling the reasoning trace is the whole point (and stripping them breaks teacher conditioning $\log \pi_{\text{teacher}}(y_t \mid x, y_{<t})$), whereas during eval `strip_thinking()` removes everything up to `</think>` before `math-verify` grades the answer (with `try_extract_without_anchor=False`), otherwise draft `\boxed{}` attempts inside the scratchpad pollute final-answer scoring.

on the infra side: `transformers>=5.x` removed `warmup_ratio` (so we compute `warmup_steps=max(1, int(0.1 * max_steps))` directly), both student and teacher are explicitly loaded in `torch.bfloat16` before handing them to `PGOPDTrainer` so the `14B` teacher doesn't quietly load in FP32 and OOM, and for overnight Modal runs we learned the hard way that `modal run --detach` with a synchronous `.remote()` call still sends a cancellation signal when your laptop goes to sleep (lost an overnight run at step 27 because of that, lol). adding a `--spawn` flag to `modal_app.py` that calls `.spawn()` and exits the local client immediately fixed it completely.

## track a v1: 2048-token rollouts on DeepScaleR

for v1 we ran 100 steps of `PG-OPD` on 4,000 shuffled prompts from `agentica-org/DeepScaleR-Preview-Dataset` (AIME 1984–2023, AMC, Omni-MATH — zero AIME'24/25 leakage), with LoRA `r=32, lora_alpha=64` on all attention + MLP projections, effective batch size `32` (`per_device_train_batch_size=4`, `gradient_accumulation_steps=8`), `max_completion_length=2048`, `learning_rate=5e-5` (cosine decay, 10% warmup), and colocated vLLM (`vllm_gpu_memory_utilization=0.25`).

training itself was super clean — 100 steps finished in 62m 48s (~37.7s/step), `pg_opd/reverse_kl` dropped by ~61% from `0.2229` (step 1) down to `0.0874` (step 100, low of `0.0822` at step 99), and there was zero premature `EOS`.

on AIME'24 (`n=2`, `max_tokens=16384`), headline `avg@2` looked flat at step 50 (`36.7%`) and dipped at step 100 (`33.3%`), while precision given `\boxed{}` jumped from `81.5%` to `88.0%` (+6.5 pts). the catch was that ~97% of v1 training rollouts got cut off at `2,048` tokens, so the student almost never got teacher gradients on closing `</think>` and committing to `\boxed{}` (kinda like coaching a sprinter on their first 20 meters a thousand times and never letting them practice crossing the finish line).

## track a v2: 4096-token rollouts + 50/50 DeepScaleR & MATH L3–5 mix

for v2 we doubled `max_completion_length` to `4096` (`batch=2`, `grad_accum=16`), blended 50/50 `DeepScaleR` (2,000 prompts) with `EleutherAI/hendrycks_math` Level 3–5 official `train` split across all 7 subjects (2,000 prompts, zero `MATH-500` test overlap), lowered `learning_rate` to `2e-5`, and ran 80 steps (saving every 20 steps).

training `clipped_ratio` came down from `~97%` to `~75%`, and on a low-variance AIME'24 `n=8` eval (240 rollouts each at `16,384` tokens), v2 step-80 jumped by **+12.3 pts** in precision given `\boxed{}` (`74.6%` -> `86.9%`) and cut repetition loops from `3` down to `0`. the catch was that `75%` of training rollouts were still getting clipped at 4,096 tokens, so eval `clipped_ratio` crept up `+7.9 pts` (`50.8%` -> `58.8%`) and ate the headline `avg@8` gain (`36.7%` -> `35.8%`).

## track a v3: 2x A100 disaggregated `vllm_mode="server"` + 12,288-token rollouts

to actually let the student finish its thinking traces during training, we moved to a **2x `A100-80GB` (`A100-80GB:2`) disaggregated setup** (`src/train_track_a.py` + `modal_app.py`):

1. **GPU 0 (dedicated rollout server):** `trl vllm-serve` pinned to `CUDA_VISIBLE_DEVICES=0` on `127.0.0.1:8000` serving `Qwen/Qwen3-1.7B` with `--max_model_len 14336 --gpu_memory_utilization 0.85`, polled on `/health/` before training starts and cleaned up in `try...finally`.
2. **GPU 1 (training + teacher):** PyTorch trainer pinned to `CUDA_VISIBLE_DEVICES=1` before importing `torch`, running the student (`Qwen/Qwen3-1.7B`, fresh LoRA `r=32, lora_alpha=64`) + frozen `Qwen/Qwen3-14B` teacher in `torch.bfloat16` with `vllm_mode="server"`, `max_completion_length=12288`, `per_device_train_batch_size=1`, `gradient_accumulation_steps=32` (eff. batch 32), `learning_rate=2e-5` (cosine, 10% warmup), `max_steps=60`, `save_steps=10`, `VolumeCommitCallback`, and `get_last_checkpoint` auto-resume.

the 12K rollout cap completely flipped the training dynamics — in the 2-step sanity check, training `clipped_ratio` dropped from `~97%` (v1) and `~75%` (v2) all the way down to **`21.9%–25.0%`** (so **75–78% of training rollouts finished cleanly**, with `mean_terminated_length` around `4.7K–5.4K` tokens).

### v3 checkpoint trajectory on AIME'24 `n=8` (`max_tokens=16384`, 240 rollouts each)

| checkpoint | **`avg@8`** | `pass@8` | `boxed_rate` | **acc given `\boxed{}`** | `clipped_ratio` | `mean_tokens` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| step 0 (`Qwen3-1.7B` baseline) | `36.7%` (`88/240`) | `73.3%` | `49.2%` | `74.6%` (`88/118`) | `50.8%` | `13,428` |
| v3 step-10 | `37.5%` (+0.8 pts) | `66.7%` | `43.8%` | `85.7%` (+11.1 pts) | `56.3%` | `13,890` |
| v3 step-20 | `35.4%` (-1.3 pts) | `63.3%` | `40.8%` | `86.7%` (+12.1 pts) | `59.2%` | `14,046` |
| **v3 step-30 (peak)** | **`38.8%` (+2.1 pts)** | `66.7%` | `44.2%` | **`87.7%` (+13.1 pts)** | `55.8%` | `13,781` |
| v3 step-40 | `37.1%` (+0.4 pts) | `60.0%` | `42.9%` | `86.4%` (+11.8 pts) | `57.1%` | `13,655` |
| v3 step-60 | `32.9%` (-3.8 pts) | `63.3%` | `38.8%` | `84.9%` (+10.3 pts) | `61.3%` | `14,024` |

`checkpoint-30` clearly peaked on both `avg@8` (`38.8%`) and boxed precision (`87.7%`, cutting wrong boxed answers from `25.4%` down to `12.3%`). and notice how every v3 checkpoint added `+350` to `+600` tokens, which meant the `16,384`-token eval cap was still clipping ~56% of rollouts and hiding the real gain.

### the 32K eval showdown: AIME'24 `n=8` (`max_tokens=32768`, 240 rollouts each)

once we gave the models a `32,768`-token eval budget (`max_model_len=36864`), the clipping wall vanished and `v3 step-30` broke 50% on AIME'24 — and even better, `v3 step-60` (which looked like a collapse at `32.9%` under the 16K cap) jumped straight to `50.0%` with `61.2%` boxed precision (closing ~40% of the 1.7B -> 14B precision gap!):

| run (`n=8`, 240 rollouts) | **`avg@8`** | `pass@8` | `boxed_rate` | **acc given `\boxed{}`** | `clipped_ratio` | `mean_tokens` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen3-1.7B` baseline | `44.6%` (`107/240`) | `76.7%` | `92.9%` | `48.0%` (`107/223`) | `7.5%` | `17,954` |
| **track a v3 step-30** | **`50.4%`** (+5.8, `121/240`) | `76.7%` | `87.1%` | `57.9%` (+9.9) | `12.9%` | `19,182` |
| **track a v3 step-60** | **`50.0%`** (+5.4, `120/240`) | `76.7%` | `81.7%` | **`61.2%`** (+13.2) | `18.3%` | `20,028` |
| `Qwen3-14B` teacher | `80.0%` (`192/240`) | `90.0%` | `98.3%` | `81.4%` (`192/236`) | `1.7%` | `13,658` |

so 30 steps of `PG-OPD` (just `960` on-policy rollouts with an `r=32` LoRA) pushed `Qwen3-1.7B` from **`44.6%` -> `50.4%` `avg@8`** on AIME'24, and by step 60 its answer precision when it finishes thinking climbed by **+13.2 pts** (`48.0%` -> `61.2%`).

## 1-prompt opd: how much can you distill from a single problem?

after seeing how fast `PG-OPD` moved the needle in just 10–30 steps, we wanted to test a slightly crazy question: what happens if you strip away the entire 4,000-prompt dataset and run `PG-OPD` on literally **one** math prompt?

we set up `src/train_one_prompt.py` with the exact same 2x `A100-80GB` disaggregated `vllm_mode="server"` setup (`max_completion_length=12288`, eff. batch 32, `lr=2e-5`, fresh `r=32` LoRA on `Qwen/Qwen3-1.7B`), repeating a single calculus limit prompt for 30 steps (2h runtime):

> `Evaluate the limit: $\lim_{x \to \infty} \sqrt{x} \left(\sqrt[3]{x+1} - \sqrt[3]{x-1}\right)$`

during training, `pg_opd/reverse_kl` dropped smoothly down to `0.0888` and `clipped_ratio` fell all the way to `3.1%` (96.9% of rollouts finishing cleanly). then we evaluated `step-10`, `step-20`, and `step-30` on AIME'24 32K `n=8` (240 rollouts each):

| run (`n=8`, 32K, 240 rollouts) | **`avg@8`** | `pass@8` | `boxed_rate` | **acc given `\boxed{}`** | `clipped_ratio` | `mean_tokens` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen3-1.7B` baseline | `44.6%` (`107/240`) | `76.7%` | `92.9%` | `48.0%` (`107/223`) | `7.5%` | `17,954` |
| **1-prompt step-10** | **`47.5%`** (+2.9, `114/240`) | `76.7%` | `87.5%` | `54.3%` (+6.3, `114/210`) | `12.5%` | `19,387` |
| 1-prompt step-20 | `47.1%` (+2.5, `113/240`) | `73.3%` | `84.2%` | **`55.9%`** (+7.9, `113/202`) | `15.8%` | `19,692` |
| 1-prompt step-30 | `46.7%` (+2.1, `112/240`) | `76.7%` | `85.8%` | `54.4%` (+6.4, `112/206`) | `14.2%` | `19,923` |
| track a v3 step-30 (4K prompts) | `50.4%` (+5.8, `121/240`) | `76.7%` | `87.1%` | `57.9%` (+9.9) | `12.9%` | `19,182` |

honestly this is super cool — a single calculus limit prompt beat the baseline at every checkpoint and recovered **half of the full 4,000-prompt Track A v3 gain** right at step 10 (`+2.9 pts` `avg@8`, `+6.3 pts` boxed precision), with the exact same behavioral fingerprint (`+1.4K–2.0K` thinking tokens, slightly lower `boxed_rate`, much higher precision when it finishes). after step 10 it basically plateaus as it saturates on that one prompt, which tells you something pretty neat: a big chunk of what `PG-OPD` transfers early on isn't prompt-specific math facts, it's general reasoning and self-verification habits from the `14B` teacher's token distribution, and then prompt diversity is what carries you past `50%`.

## repo layout & running it

```text
judge-me-please/
├── modal_app.py            # modal image, persistent volume (/vol), 2x A100 + eval cli
├── src/
│   ├── pg_opd_trainer.py   # PGOPDTrainer (sampled-token reverse KL + stop-grad advantage)
│   ├── train_track_a.py    # track a v3: 2-GPU vllm_mode="server", 12K rollouts, 50/50 mix
│   ├── train_one_prompt.py # standalone 1-prompt PG-OPD on the same 2-GPU server setup
│   └── train_smoke.py      # legacy 20-step smoke test
└── eval/
    ├── __init__.py
    └── eval_math.py        # batched vLLM eval (AIME24/25, MATH-500) + math-verify + W&B
```

run Track A v3 training detached (2x `A100-80GB`, local client exits immediately):

```bash
uv run modal run --detach modal_app.py \
  --mode train_track_a \
  --max-steps 60 \
  --max-completion-length 12288 \
  --learning-rate 2e-5 \
  --save-steps 10 \
  --output-dir /vol/checkpoints/track_a_v3_1.7b_from_14b \
  --spawn
```

run the 1-prompt OPD experiment detached:

```bash
uv run modal run --detach modal_app.py \
  --mode train_one_prompt \
  --max-steps 30 \
  --max-completion-length 12288 \
  --learning-rate 2e-5 \
  --save-steps 10 \
  --output-dir /vol/checkpoints/one_prompt_1.7b_from_14b \
  --spawn
```

run AIME'24 `n=8` eval at `32K` on a saved adapter:

```bash
uv run modal run --detach modal_app.py \
  --mode eval \
  --model-name Qwen/Qwen3-1.7B \
  --lora-path /vol/checkpoints/track_a_v3_1.7b_from_14b/checkpoint-30 \
  --tag aime_think_track_a_v3_step30_32k_n8 \
  --benchmark aime24 \
  --n-samples 8 \
  --max-tokens 32768 \
  --max-model-len 36864 \
  --spawn
```
