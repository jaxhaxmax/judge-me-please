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

## track a v1: where we ended up

we ran 100 steps of `PG-OPD` (`src/train_track_a.py`) on 4,000 shuffled prompts from `agentica-org/DeepScaleR-Preview-Dataset` (AIME 1984–2023, AMC, Omni-MATH — zero AIME'24/25 leakage), with LoRA `r=32, lora_alpha=64` on all attention + MLP projections, effective batch size `32` (`per_device_train_batch_size=4`, `gradient_accumulation_steps=8`), `max_completion_length=2048`, `learning_rate=5e-5` (cosine decay, 10% warmup), and colocated vLLM (`vllm_gpu_memory_utilization=0.25`).

training itself was super clean — 100 steps finished in 62m 48s (~37.7s/step), `pg_opd/reverse_kl` dropped by ~61% from `0.2229` (step 1) down to `0.0874` (step 100, hitting a low of `0.0822` at step 99), `grad_norm` stayed smooth (`2.47` -> `1.25`), and there was zero premature `EOS`.

then we evaluated both step-50 and step-100 on AIME'24 with the exact same baseline settings (`benchmark=aime24`, `n=2`, `max_tokens=16384`, `max_model_len=18432`, `enable_thinking=True`):

| checkpoint | `avg@2` | `pass@2` | `boxed_rate` | **accuracy given `\boxed{}`** | `clipped_ratio` | `mean_tokens` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen3-1.7B` baseline | `36.7%` | `46.7%` | `45.0%` | `81.5%` | `55.0%` | `13,586` |
| track a step-50 | `36.7%` | `46.7%` | `41.7%` | **`88.0%` (+6.5 pts)** | `58.3%` | `13,674` |
| track a step-100 | `33.3%` | `36.7%` | `40.0%` | `83.3%` (+1.8 pts) | `60.0%` | `14,302` |
| `Qwen3-14B` teacher | `66.7%` | `76.7%` | `66.7%` | `100.0%` | `33.3%` | `11,565` |

at first glance `avg@2` looked flat at step 50 (`36.7%`) and dipped at step 100 (`33.3%`), which felt a bit disappointing until we looked at precision when the model actually finishes (`avg@2 / boxed_rate`). at step 50, whenever the `1.7B` student actually made it to `\boxed{}`, its accuracy jumped from `81.5%` to `88.0%` (+6.5 pts, which is honestly a really nice signal that `PG-OPD` *is* transferring `14B`'s reasoning).

so why didn't headline `avg@2` move? basically clipping ate the entire gain. during training, ~97% of rollouts hit the `2,048` token ceiling on DeepScaleR problems, which means the student almost never received teacher gradients on closing `</think>`, committing to `\boxed{}`, and hitting `EOS` (kinda like coaching a sprinter on their first 20 meters a thousand times and never letting them practice crossing the finish line). as a result, `clipped_ratio` at 16K eval crept up monotonically (`55.0%` -> `58.3%` -> `60.0%`) and `mean_tokens` drifted from `13,586` up to `14,302`, cancelling out the +6.5 pt precision jump. and step 50 beat step 100 on every single metric (`avg@2`, `pass@2`, precision, length), which tells us `5e-5` over 100 steps overshot on an already post-trained `1.7B` model.

## how we're improving it (track a v2)

to turn that +6.5 pt precision jump into an actual `avg@2` gain on AIME'24, we need the student to get teacher supervision on *finishing* problems instead of just starting them. three targeted changes lined up next:

1. **double training rollout length to `4096`** (matching Thinking Machines' training length): set `max_completion_length=4096`, drop `per_device_train_batch_size=2`, and bump `gradient_accumulation_steps=16` so effective batch size stays at `32` rollouts/step without spiking peak logit VRAM on the single `A100-80GB`.
2. **mix in medium-horizon math prompts (50/50 with DeepScaleR)**: blend 50% `DeepScaleR` with 50% MATH Level 3–5 (`DigitalLearningGmbH/MATH-lighteval` or `hendrycks/competition_math` train split) so training `completions/clipped_ratio` comes down from `~0.97` to `~0.50–0.65`, meaning 35–50% of training rollouts actually close `</think>`, emit `\boxed{}`, and hit `EOS` under `14B`'s gradients.
3. **lower `learning_rate` to `2e-5` and run `60–80` steps**: since step 50 beat step 100 everywhere, dialing back the LR and step count should avoid overshooting the post-trained student.

## repo layout & running it

```text
judge-me-please/
├── modal_app.py            # modal image, persistent volume (/vol), cli entrypoints
├── src/
│   ├── pg_opd_trainer.py   # PGOPDTrainer (sampled-token reverse KL + stop-grad advantage)
│   ├── train_track_a.py    # track a: Qwen3-1.7B <- Qwen3-14B on DeepScaleR
│   └── train_smoke.py      # legacy 20-step smoke test
└── eval/
    ├── __init__.py
    └── eval_math.py        # batched vLLM eval (AIME24/25, MATH-500) + math-verify + W&B
```

run training detached (local client exits immediately, safe to close laptop):

```bash
uv run modal run --detach modal_app.py --mode train_track_a --max-steps 100 --spawn
```

run AIME'24 eval on a saved adapter:

```bash
uv run modal run --detach modal_app.py \
  --mode eval \
  --model-name Qwen/Qwen3-1.7B \
  --lora-path /vol/checkpoints/track_a_1.7b_from_14b/checkpoint-50 \
  --tag aime_think_track_a_step50 \
  --benchmark aime24 \
  --n-samples 2 \
  --max-tokens 16384 \
  --max-model-len 18432 \
  --spawn
```
