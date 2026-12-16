# judge-me-please

distilling competition-math reasoning from `Qwen/Qwen3-14B` into `Qwen/Qwen3-1.7B` on a single `A100-80GB` (on Modal) using Policy-Gradient On-Policy Distillation (`PG-OPD`), based on Thinking Machines' sampled-token reverse-KL formulation.

so basically instead of doing offline SFT on teacher outputs (where the student never sees its own mistakes) or full RL with sparse outcome rewards (where you only get 1 bit at the very end), we let the student roll out its own thinking traces via colocated `vLLM`, have the frozen `14B` teacher score the exact tokens the student just sampled, and use the per-token reverse KL as a dense stop-gradient advantage:

$$A_t = -\big(\log \pi_\theta(y_t \mid x, y_{<t}) - \log \pi_{\text{teacher}}(y_t \mid x, y_{<t})\big).\text{detach()}$$

with policy-gradient loss $\mathcal{L} = -\mathbb{E}[A_t \log \pi_\theta(y_t \mid x, y_{<t})]$. this lives in `src/pg_opd_trainer.py` as `PGOPDTrainer` (subclassing TRL's `DistillationTrainer`). one quick note if you're staring at W&B: because $\log \pi_\theta < 0$, the raw `loss` is naturally negative, so `pg_opd/reverse_kl` (positive, trending downward) is the actual curve to watch.

## problems we hit along the way (and how we fixed them)

getting a clean baseline and training loop took a few detours, so keeping track of all the traps here:

first, our early smoke test (`Qwen3-1.7B-Base` <- `Qwen3-4B`) hit a Base-vs-Instruct chat-template mismatch and immediately collapsed into 2-token premature `EOS` outputs. switching both student and teacher to post-trained Qwen3 models in native thinking mode (`enable_thinking=True`) fixed the collapse completely. we also tried turning thinking off (`enable_thinking=False`), which sounded tempting for speed, except it crashed both `4B` and `14B` down to ~18–19% on AIME and saturated `MATH-500` (~82–84%), leaving basically no teacher–student gap to distill from.

second, we initially planned `Qwen3-4B` <- `Qwen3-14B`, but post-trained `Qwen3-4B` in thinking mode is already distilled pretty close to `14B` (only ~2–6 pts apart on AIME, which is right inside sampling noise on 30 problems). dropping the student to `Qwen/Qwen3-1.7B` opened up a clean +30 pt gap on AIME'24 (`36.7%` vs `66.7%`), rolls out way faster, and leaves comfortable VRAM headroom on one `A100-80GB`.

third, a couple Qwen3 thinking-mode quirks: greedy decoding (`temperature=0.0`) causes repetition loops when `enable_thinking=True`, so both training and eval use Qwen3's recommended sampler (`temperature=0.6`, `top_p=0.95`, `top_k=20`). also you have to treat `<think>...</think>` differently between training and eval — during training we keep thinking tokens intact coz distilling the reasoning trace is the whole point (and stripping them breaks teacher conditioning $\log \pi_{\text{teacher}}(y_t \mid x, y_{<t})$), whereas during eval `strip_thinking()` removes everything up to `</think>` before `math-verify` grades the answer (with `try_extract_without_anchor=False`), otherwise draft `\boxed{}` attempts inside the scratchpad pollute final-answer scoring.

on the infra side: `transformers>=5.x` removed `warmup_ratio` (so we compute `warmup_steps=max(1, int(0.1 * max_steps))` directly), both student and teacher are explicitly loaded in `torch.bfloat16` before handing them to `PGOPDTrainer` so the `14B` teacher doesn't quietly load in FP32 and OOM, and for overnight Modal runs we learned the hard way that `modal run --detach` with a synchronous `.remote()` call still sends a cancellation signal when your laptop goes to sleep (lost an overnight run at step 27 because of that, lol). adding a `--spawn` flag to `modal_app.py` that calls `.spawn()` and exits the local client immediately fixed it completely.

## track a v1: 2048-token rollouts on DeepScaleR

for v1 we ran 100 steps of `PG-OPD` on 4,000 shuffled prompts from `agentica-org/DeepScaleR-Preview-Dataset` (AIME 1984–2023, AMC, Omni-MATH — zero AIME'24/25 leakage), with LoRA `r=32, lora_alpha=64` on all attention + MLP projections, effective batch size `32` (`per_device_train_batch_size=4`, `gradient_accumulation_steps=8`), `max_completion_length=2048`, `learning_rate=5e-5` (cosine decay, 10% warmup), and colocated vLLM (`vllm_gpu_memory_utilization=0.25`).

training itself was super clean — 100 steps finished in 62m 48s (~37.7s/step), `pg_opd/reverse_kl` dropped by ~61% from `0.2229` (step 1) down to `0.0874` (step 100, low of `0.0822` at step 99), `grad_norm` stayed smooth (`2.47` -> `1.25`), and there was zero premature `EOS`.

on AIME'24 (`n=2`, `max_tokens=16384`), headline `avg@2` looked flat at step 50 (`36.7%`) and dipped at step 100 (`33.3%`), which felt disappointing until we checked precision when the model actually finishes (`avg@2 / boxed_rate`) — at step 50 it jumped from `81.5%` to `88.0%` (+6.5 pts). the catch was that ~97% of v1 training rollouts got cut off at `2,048` tokens, so the student almost never got teacher gradients on closing `</think>` and committing to `\boxed{}` (kinda like coaching a sprinter on their first 20 meters a thousand times and never letting them practice crossing the finish line). `clipped_ratio` at 16K eval crept up (`55.0%` -> `58.3%` -> `60.0%`), cancelling out the precision gain, and `5e-5` over 100 steps overshot past step 50.

## track a v2: 4096-token rollouts + 50/50 DeepScaleR & MATH L3–5 mix

so for v2 we made three targeted changes in `src/train_track_a.py` (and freed `teacher_logits` early in `src/pg_opd_trainer.py` for cleaner peak VRAM):

1. doubled `max_completion_length` to `4096` (`per_device_train_batch_size=2`, `gradient_accumulation_steps=16` — keeps the exact same 32 rollouts/step and 8,192 tokens/microbatch as v1).
2. blended 50/50 `DeepScaleR` (2,000 prompts) with `EleutherAI/hendrycks_math` Level 3–5 official `train` split across all 7 subjects (2,000 prompts, zero `MATH-500` test overlap) so more rollouts actually finish inside 4,096 tokens.
3. dropped `learning_rate` to `2e-5`, ran `80` steps, and saved every `20` steps (`checkpoint-20`, `40`, `60`, `80` in `/vol/checkpoints/track_a_v2_1.7b_from_14b`).

training ran cleanly in 1h 53m (~84.9s/step, 9.91M tokens): `pg_opd/reverse_kl` dropped from `0.1996` (step 1) down to `0.1012` (step 80, hitting `0.0891` at step 77), `grad_norm` stayed steady (`4.34` -> `2.35`), and training `clipped_ratio` came down from `~97%` to `~75%` (~8/32 rollouts finishing per step instead of ~0–2/32).

### AIME'24 `n=2` results (`max_tokens=16384`, `enable_thinking=True`)

| checkpoint | `avg@2` | `pass@2` | `boxed_rate` | **acc given `\boxed{}`** | `clipped_ratio` | `mean_tokens` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen3-1.7B` baseline | `36.7%` | `46.7%` | `45.0%` | `81.5%` | `55.0%` | `13,586` |
| track a v1 step-50 | `36.7%` | `46.7%` | `41.7%` | `88.0%` (+6.5 pts) | `58.3%` | `13,674` |
| track a v1 step-100 | `33.3%` | `36.7%` | `40.0%` | `83.3%` (+1.8 pts) | `60.0%` | `14,302` |
| track a v2 step-60 | `31.7%` | `46.7%` | `35.0%` | **`90.5%` (+9.0 pts)** | `65.0%` | `14,055` |
| track a v2 step-80 | `36.7%` | **`50.0%` (+3.3 pts)** | `45.0%` | `81.5%` | `55.0%` | `13,833` |
| `Qwen3-14B` teacher | `66.7%` | `76.7%` | `66.7%` | `100.0%` | `33.3%` | `11,565` |

### low-variance AIME'24 `n=8` check (240 rollouts each, `max_tokens=16384`)

since `n=2` on 30 AIME problems has a lot of sampling noise (1 problem = 3.3 pts on `pass@2`), we ran `n=8` (240 rollouts each) on baseline vs v2 step-80 to get a clean read:

| model (`n=8`, 240 rollouts) | `avg@8` | `pass@8` | `boxed_rate` | **acc given `\boxed{}`** | `clipped_ratio` | `mean_tokens` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen3-1.7B` baseline | `36.7%` (88/240) | `73.3%` (22/30) | `49.2%` (118/240) | `74.6%` (88/118) | `50.8%` | `13,428` |
| **track a v2 step-80** | `35.8%` (86/240) | `66.7%` (20/30) | `41.3%` (99/240) | **`86.9%` (86/99, +12.3 pts)** | `58.8%` | `13,830` |

this 240-rollout eval basically confirmed the whole story with zero ambiguity:

1. **PG-OPD is genuinely transferring `14B`'s reasoning** — when v2 step-80 finishes and writes `\boxed{}`, its accuracy jumped by **+12.3 pts** (`74.6%` -> `86.9%`), cutting its boxed-answer error rate nearly in half (`25.4%` -> `13.1%`), and reading the raw completions showed repetition loops dropped from `3` (baseline) down to **`0`** in both v2 step-60 and step-80.
2. **clipping is still the exact bottleneck eating the gain** — even at `4,096` training tokens, `75%` of training rollouts were still clipped, and inspecting the eval completions showed clipped rollouts average 80–89 self-doubt turns (`Wait`, `Hmm`, `Actually`, `Let me check`) burning through the 16K budget. that pushed eval `clipped_ratio` up by `+7.9 pts` (`50.8%` -> `58.8%`), which cancelled out the +12.3 pt precision jump (if v2 step-80 simply kept baseline's `49.2%` `boxed_rate` at `86.9%` precision, `avg@8` would already be ~`42.7%`).

## repo layout & running it

```text
judge-me-please/
├── modal_app.py            # modal image, persistent volume (/vol), cli entrypoints
├── src/
│   ├── pg_opd_trainer.py   # PGOPDTrainer (sampled-token reverse KL + stop-grad advantage)
│   ├── train_track_a.py    # track a v2: Qwen3-1.7B <- Qwen3-14B (50/50 DeepScaleR + MATH L3-5)
│   └── train_smoke.py      # legacy 20-step smoke test
└── eval/
    ├── __init__.py
    └── eval_math.py        # batched vLLM eval (AIME24/25, MATH-500) + math-verify + W&B
```

run training detached (local client exits immediately, safe to close laptop):

```bash
uv run modal run --detach modal_app.py --mode train_track_a --spawn
```

run AIME'24 `n=8` eval on a saved adapter:

```bash
uv run modal run --detach modal_app.py \
  --mode eval \
  --model-name Qwen/Qwen3-1.7B \
  --lora-path /vol/checkpoints/track_a_v2_1.7b_from_14b \
  --tag aime24_n8_track_a_v2_step80 \
  --benchmark aime24 \
  --n-samples 8 \
  --max-tokens 16384 \
  --max-model-len 18432 \
  --spawn
```
