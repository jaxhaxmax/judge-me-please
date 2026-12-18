# judge-me-please

distilling competition-math reasoning from `Qwen/Qwen3-14B` into `Qwen/Qwen3-1.7B` on Modal using Policy-Gradient On-Policy Distillation (`PG-OPD`), inspired by Thinking Machines Lab's [On-Policy Distillation](https://thinkingmachines.ai/blog/on-policy-distillation/) post.

the short version: 30 steps of `PG-OPD` (960 on-policy rollouts, `r=32` LoRA, ~2h on 2x `A100-80GB`, ~\$12 of training compute) pushed `Qwen3-1.7B` from **`44.6%` to `50.4%` `avg@8`** on AIME'24 at 32K (`107/240` to `121/240`, `+5.83 pts`, paired bootstrap `p = 0.0484`), cut wrong boxed answers from `116` down to `88` (and down to `76` by step 60), and cost **\$97.06** total across all 37 Modal apps (every dead end, training run, and 16K/32K eval combined).

this README is the full lab notebook behind the [blog post](https://jayshukla.bearblog.dev/judge-me-please-on-policy-distillation/), including all the infra traps, early `v1`/`v2` runs, qualitative trace audits, paired bootstrap numbers, and exact Modal billing that didn't fit into the shorter writeup.

> **quick glossary:** **AIME'24** is a 30-problem high-school competition math exam (integer answers 0 to 999). **avg@8** means sampling 8 independent attempts per problem (240 rollouts total) and averaging accuracy across all 240. **LoRA** means freezing the 1.7B base weights and only training small low-rank adapter matrices (~140 MB).

## how PG-OPD works here

so basically instead of doing offline SFT on static teacher outputs (where the student never sees its own mistakes and spirals once off-distribution) or sparse outcome RL (where you get 1 pass/fail bit after 10,000 tokens of scratchpad), i let the student sample its own `<think>...</think>` traces via `vLLM`, have the frozen `14B` teacher score the exact tokens the student just sampled, and use the per-token reverse KL as a dense stop-gradient advantage:

$$A_t = -\big(\log \pi_\theta(y_t \mid x, y_{<t}) - \log \pi_{\text{teacher}}(y_t \mid x, y_{<t})\big).\text{detach()}$$

$$\mathcal{L} = -\mathbb{E}\big[A_t \log \pi_\theta(y_t \mid x, y_{<t})\big]$$

this lives in [`src/pg_opd_trainer.py`](src/pg_opd_trainer.py) as `PGOPDTrainer` (subclassing TRL's `DistillationTrainer`). three practical details in the trainer:

1. **memory:** both student and frozen teacher forward passes use `logits_to_keep = completion_len + 1` (never materializing prompt logits), compute token log-probs via `selective_log_softmax`, and immediately `del teacher_logits` inside `torch.no_grad()`.
2. **negative raw loss on W&B:** because $\log \pi_\theta < 0$ and $-A_t = \text{KL}_t > 0$, raw `loss` logs as negative (`-0.7` to `-3.5`). ignore raw `loss` and watch **`pg_opd/reverse_kl`** (positive, should trend smoothly down).
3. **no verifier required during training:** the only supervision signal is the `14B` teacher's token distribution on the student's own rollouts.

## every engineering trap i hit (and how i fixed it)

getting a clean training and eval loop took a bunch of detours, so keeping the complete list here so nobody has to step on the same rakes:

- **Base-vs-Instruct chat-template collapse:** my first smoke test (`src/train_smoke.py`, `Qwen3-1.7B-Base` learning from `Qwen3-4B`) hit a chat-template mismatch and immediately collapsed into 2-token premature `EOS` outputs. both student and teacher must be post-trained Qwen3 models running in native thinking mode (`enable_thinking=True`).
- **turning thinking off broke the benchmark:** `enable_thinking=False` sounded tempting for speed, except it crashed both `Qwen3-4B` and `Qwen3-14B` down to ~18 to 19% on AIME and saturated `MATH-500` (~82 to 84%), leaving no teacher-student gap to distill from.
- **`Qwen3-4B` from `Qwen3-14B` had almost no gap:** post-trained `Qwen3-4B` in thinking mode is already distilled close to `14B` (~2 to 6 pts apart on AIME, right inside 30-problem sampling noise). dropping the student to `Qwen/Qwen3-1.7B` opened a clean `+30 pt` gap at 16K (`36.7%` vs `66.7%`) and `+35.4 pts` at 32K (`44.6%` vs `80.0%`).
- **Qwen3 thinking-mode sampler & grading asymmetry:** greedy decoding (`temperature=0.0`) causes repetition loops under `enable_thinking=True`, so both training and eval use Qwen3's recommended sampler (`temperature=0.6`, `top_p=0.95`, `top_k=20`). during training i keep `<think>...</think>` intact (stripping it breaks teacher conditioning on $y_{<t}$), while at eval time `strip_thinking()` in [`eval/eval_math.py`](eval/eval_math.py) removes everything up to `</think>` before `math-verify` grades the final response (`try_extract_without_anchor=False`) so draft `\boxed{}` attempts inside the scratchpad never pollute scoring.
- **`transformers>=5.x` dropped `warmup_ratio`:** computed `warmup_steps = max(1, int(0.1 * max_steps))` directly.
- **FP32 teacher OOM:** passing a model name string can quietly load `14B` in FP32, so both student and teacher are explicitly loaded via `AutoModelForCausalLM.from_pretrained(..., torch_dtype=torch.bfloat16)` before constructing `PGOPDTrainer`.
- **HuggingFace MATH dataset traps:** `DigitalLearningGmbH/MATH-lighteval` returned HTTP 404, `hendrycks/competition_math` returned HTTP 401 (gated), and `qwedsacf/competition_math` merges train+test into one split (risking `MATH-500` leakage). fixed by loading `EleutherAI/hendrycks_math` official `split="train"` across all 7 subjects (`algebra`, `counting_and_probability`, `geometry`, `intermediate_algebra`, `number_theory`, `prealgebra`, `precalculus`, 7,500 train rows total) filtered to Levels 3 to 5, giving zero `MATH-500` overlap.
- **Modal `--detach` laptop-sleep cancellation:** my very first Track A v1 run called `train_track_a.remote(...)` synchronously under `modal run --detach`; ~2 minutes after closing the laptop, Modal killed the container at step 27 with zero checkpoints saved (`save_steps=50`). fixed by adding `--spawn` in [`modal_app.py`](modal_app.py) so `local_entrypoint` spawns the remote job, prints `call_id`, and exits in ~15 seconds with zero local client attached, alongside `VolumeCommitCallback` on every `save_steps`, `retries=modal.Retries(max_retries=3)`, `single_use_containers=True`, `vol.reload()`, and `get_last_checkpoint` auto-resume.
- **2-GPU CUDA device isolation (`vllm_mode="server"`):** in [`src/train_track_a.py`](src/train_track_a.py) and [`src/train_one_prompt.py`](src/train_one_prompt.py), `trl vllm-serve` is spawned first with `CUDA_VISIBLE_DEVICES=0`, and `os.environ["CUDA_VISIBLE_DEVICES"] = "1"` is set in the parent process **before** importing `torch`, `transformers`, `peft`, or `trl` (asserting `torch.cuda.device_count() == 1`).
- **eval defaults & timeouts:** bumped `eval_model` timeout from `2h` to `4h` for `Qwen3-14B` at 32K `n=8` (which took 1h 54m), and note that `modal_app.py` defaults (`benchmark="aime"`, `n_samples=4`, `max_tokens=24576`) differ from `eval_math.py`, so always pass `--benchmark`, `--n-samples`, `--max-tokens`, and `--max-model-len` explicitly.

## chronological experiment log (`v1`, `v2`, `v3`, and `1-prompt`)

### track a v1: 2,048-token rollouts on DeepScaleR (1x `A100-80GB`, 100 steps, \$3.05)

- **setup:** colocated vLLM (`0.25`), 4,000 shuffled prompts from `agentica-org/DeepScaleR-Preview-Dataset` (AIME 1984 to 2023, AMC, Omni-MATH, zero AIME'24/25 overlap), LoRA `r=32, lora_alpha=64` on all attention + MLP projections, eff. batch `32` (`4 x 8`), `lr=5e-5`, `max_completion_length=2048`.
- **training:** 62m 48s (~37.7s/step), `pg_opd/reverse_kl` dropped ~61% (`0.2229` down to `0.0874`, low `0.0822` at step 99), `grad_norm` `2.47` down to `1.25`, zero premature `EOS`, **but `completions/clipped_ratio` sat at `94 to 100%`**.
- **what happened:** i was coaching a sprinter on their first 20 meters without ever letting them practice closing `</think>` and writing `\boxed{}`. on AIME'24 `n=2` at 16K, headline `avg@2` looked flat at step 50 (`36.7%`) and dipped at step 100 (`33.3%`), even though accuracy *given `\boxed{}`* jumped from `81.5%` to `88.0%` (`+6.5 pts`).

### track a v2: 4,096-token rollouts + 50/50 DeepScaleR & MATH L3-5 mix (1x `A100-80GB`, 80 steps, \$5.41)

- **setup:** doubled `max_completion_length` to `4096` (`batch=2 x grad_accum=16`), lowered `lr=2e-5`, blended 2,000 DeepScaleR + 2,000 `EleutherAI/hendrycks_math` Level 3 to 5 train prompts, ran 80 steps (1h 53m, ~84.9s/step).
- **training:** `reverse_kl` dropped from `0.1996` to `0.0891` min (`0.1012` at step 80); `clipped_ratio` came down from ~`97%` to ~`75%` (~8/32 rollouts finishing per step).
- **qualitative trace audit (`n=2` 16K completions):**
  - repetition loops in clipped rollouts: baseline `3/33` down to **v2 step-60 `0/39`** and **v2 step-80 `0/33`** (`PG-OPD` eliminated repetition loops).
  - self-verification turns (`Wait`/`Hmm`/`Actually`/`Let me check`): `80 to 89` per clipped completion vs `57 to 65` per finished completion.
  - gold answer appeared inside clipped `<think>`: baseline `5/33`, v2 step-60 `9/39`, v2 step-80 `6/33`.
- **eval (`n=2` and `n=8` at 16K):** on low-variance AIME'24 `n=8` (240 rollouts), v2 step-80 jumped **+12.3 pts** in accuracy given `\boxed{}` (`74.6%` to `86.9%`), yet headline `avg@8` still ticked down (`36.7%` to `35.8%`) because `75%` training clipping was still too high and eval clipping crept up `+7.9 pts` (`50.8%` to `58.8%`).

#### early 16K `n=2` eval table (60 rollouts each, `max_tokens=16384`)

| run | `avg@2` | `pass@2` | `boxed_rate` | acc given `\boxed{}` | `clipped_ratio` | `mean_tokens` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen3-1.7B` baseline | `36.7%` | `46.7%` | `45.0%` | `81.5%` | `55.0%` | `13,586` |
| v1 step-50 | `36.7%` | `46.7%` | `41.7%` | `88.0%` (+6.5) | `58.3%` | `13,674` |
| v1 step-100 | `33.3%` | `36.7%` | `40.0%` | `83.3%` (+1.8) | `60.0%` | `14,302` |
| v2 step-60 | `31.7%` | `46.7%` | `35.0%` | `90.5%` (+9.0) | `65.0%` | `14,055` |
| v2 step-80 | `36.7%` | `50.0%` | `45.0%` | `81.5%` | `55.0%` | `13,833` |
| `Qwen3-14B` teacher | `66.7%` | `76.7%` | `66.7%` | `100.0%` | `33.3%` | `11,565` |

### track a v3: 2x `A100-80GB` disaggregated `vllm_mode="server"` + 12,288-token rollouts (60 steps, \$23.82)

- **setup:** GPU 0 runs `trl vllm-serve` (`--max_model_len 14336 --gpu_memory_utilization 0.85`), GPU 1 runs student (`Qwen3-1.7B`, fresh LoRA `r=32`) + frozen `14B` teacher in `bf16`, `max_completion_length=12288`, `batch=1 x grad_accum=32`, `lr=2e-5`, 50/50 dataset mix, 60 steps saving every 10 steps (4h 17m 49s, ~257.8s/step; ~\$12 to reach peak step 30).
- **training:** `completions/clipped_ratio` collapsed from ~`97%` (v1) and ~`75%` (v2) down to **`25%`** (75% finishing cleanly, `mean_terminated_length` `5,764` tokens, `14.42M` total tokens), and `pg_opd/reverse_kl` converged to `0.0966`.

#### 16K `n=8` checkpoint trajectory (240 rollouts each, `max_tokens=16384`)

| checkpoint | `avg@8` | `pass@8` | `boxed_rate` | acc given `\boxed{}` | `clipped_ratio` | `mean_tokens` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen3-1.7B` baseline | `36.7%` (`88/240`) | `73.3%` | `49.2%` | `74.6%` | `50.8%` | `13,428` |
| v2 step-80 | `35.8%` (`86/240`) | `66.7%` | `41.3%` | `86.9%` (+12.3) | `58.8%` | `13,830` |
| v3 step-10 | `37.5%` (+0.8) | `66.7%` | `43.8%` | `85.7%` (+11.1) | `56.3%` | `13,890` |
| v3 step-20 | `35.4%` (-1.3) | `63.3%` | `40.8%` | `86.7%` (+12.1) | `59.2%` | `14,046` |
| **v3 step-30** | **`38.8%` (+2.1)** | `66.7%` | `44.2%` | **`87.7%` (+13.1)** | `55.8%` | `13,781` |
| v3 step-40 | `37.1%` (+0.4) | `60.0%` | `42.9%` | `86.4%` (+11.8) | `57.1%` | `13,655` |
| v3 step-60 | `32.9%` (-3.8) | `63.3%` | `38.8%` | `84.9%` (+10.3) | `61.3%` | `14,024` |

at 16K, `v3 step-60` looked like a `-3.8 pt` collapse, except `61.3%` of its rollouts were getting cut off mid-thought. once i lifted the eval budget to `32,768` tokens (`max_model_len=36864`), clipping fell to `7.5 to 18.3%` and step-60 flipped straight to `50.0%` (`61.2%` boxed precision):

![Eval ceiling reversal between 16K and 32K max tokens on AIME'24](docs/blog_assets/fig1_16k_vs_32k_reversal.png)

### 1-prompt OPD ablation: distilling from literally ONE problem (2x `A100-80GB`, 30 steps, \$11.21)

to test how much of `PG-OPD`'s fast early jump comes from prompt diversity vs token-level reasoning posture from `14B`, [`src/train_one_prompt.py`](src/train_one_prompt.py) runs the exact same 2-GPU v3 setup from a fresh `Qwen3-1.7B` base while repeating a single calculus limit for 30 steps (2h 00m):

$$\lim_{x \to \infty} \sqrt{x}\left(\sqrt[3]{x+1} - \sqrt[3]{x-1}\right)$$

during training, `pg_opd/reverse_kl` dropped to `0.0888` and `clipped_ratio` fell to **`3.1%`** (96.9% finishing cleanly). on AIME'24 32K `n=8`, every single checkpoint (`step-10`, `step-20`, `step-30`) beat the `1.7B` baseline, peaking right at step 10 (`47.5%`, `+2.92 pts`, `54.3%` boxed accuracy, roughly half the full-dataset gain from one prompt).

## master 32K results, paired bootstrap & length paradox

![AIME'24 32K leaderboard and mean completion tokens across all 7 runs](docs/blog_assets/fig2_32k_leaderboard.png)

all 7 models evaluated on AIME'24 `n=8` at `max_tokens=32768` (`max_model_len=36864`, 240 rollouts each; full verification and 30-problem table in [`docs/paired_stats_report.md`](docs/paired_stats_report.md)):

| model | `avg@8` | `pass@8` | correct | wrong boxed | unboxed (clipped) | acc given `\boxed{}` | `mean_tokens` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen3-1.7B` baseline | `44.6%` | `76.7%` | `107/240` | `116` | `17` (`18`) | `48.0%` | `17,953.8` |
| 1-prompt step-10 | `47.5%` | `76.7%` | `114/240` | `96` | `30` (`30`) | `54.3%` | `19,387.4` |
| 1-prompt step-20 | `47.1%` | `73.3%` | `113/240` | `89` | `38` (`38`) | `55.9%` | `19,691.9` |
| 1-prompt step-30 | `46.7%` | `76.7%` | `112/240` | `94` | `34` (`34`) | `54.4%` | `19,922.9` |
| **v3 step-30 (full data)** | **`50.4%`** | `76.7%` | **`121/240`** | `88` | `31` (`31`) | `57.9%` | `19,182.0` |
| v3 step-60 (final) | `50.0%` | `76.7%` | `120/240` | `76` | `44` (`44`) | **`61.2%`** | `20,027.9` |
| `Qwen3-14B` teacher | `80.0%` | `90.0%` | `192/240` | `44` | `4` (`4`) | `81.4%` | `13,658.4` |

### paired problem-level bootstrap (30 problems, 10,000 resamples)

| comparison | delta (pts) | SE (pts) | 95% CI (pts) | W / L / T | two-sided `p` | `P(delta <= 0)` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1-prompt step-10 vs baseline | `+2.92` | `2.66` | `[-2.08, +8.33]` | `11 / 7 / 12` | `0.3009` | `0.1465` |
| 1-prompt step-20 vs baseline | `+2.50` | `3.25` | `[-3.75, +8.75]` | `9 / 8 / 13` | `0.4719` | `0.2377` |
| 1-prompt step-30 vs baseline | `+2.08` | `2.75` | `[-3.33, +7.50]` | `9 / 5 / 16` | `0.4857` | `0.2418` |
| **v3 step-30 vs baseline** | **`+5.83`** | `2.92` | **`[+0.42, +12.08]`** | **`10 / 3 / 17`** | **`0.0484`** | **`0.0153`** |
| v3 step-60 vs baseline | `+5.42` | `3.87` | `[-2.08, +12.92]` | `13 / 6 / 11` | `0.1745` | `0.0849` |
| v3 step-30 vs 1-prompt step-10 | `+2.92` | `3.10` | `[-2.92, +8.75]` | `12 / 8 / 10` | `0.3676` | `0.1879` |
| v3 step-30 vs 1-prompt step-30 | `+3.75` | `3.01` | `[-2.08, +9.58]` | `9 / 6 / 15` | `0.2256` | `0.1109` |
| v3 step-30 vs v3 step-60 | `+0.42` | `2.78` | `[-5.00, +5.83]` | `8 / 7 / 15` | `0.9434` | `0.4746` |

### outcome breakdown, survivorship check & traces

![Raw rollout outcome breakdown at 32K across all 7 runs](docs/blog_assets/fig3_raw_outcomes_stacked.png)

- **why a `13.7K` teacher lengthened the `1.7B` student (`18.0K` to `19.2K-20.0K`):** `14B` only averages `13.7K` because it solves `192/240` cleanly in `11,345` tokens; when `14B` misses a problem, it burns `22,015` tokens just like `1.7B` (`21,035` to `23,263`). `PG-OPD` slashes `1.7B`'s early wrong boxed bluffs (`116` down to `88` and `76`), converting them into real wins (`107` up to `121`, only `+475` tokens longer at v3 step-30) and extra 32K-clipped searches (`18` up to `31` and `44`).
- **worst-case survivorship check (dividing by baseline's `223` boxed rollouts):** `1-prompt step-10` `51.1%`, `1-prompt step-20` `50.7%`, `1-prompt step-30` `50.2%`, `v3 step-60` `53.8%`, **`v3 step-30` `54.3%`**, all cleanly above baseline's `48.0%`.
- **trace highlights ([`docs/trace_candidates.md`](docs/trace_candidates.md)):** on AIME'24 Problem `27` (gold `55`), baseline fell for a fake exam-typo rationalization to box `66` **6/8 times** (`2/8` correct, `12,817` tok sample), while `1-prompt step-10` hit `5/8` and `v3 step-30` / `v3 step-60` hit **`7/8`** via clean binary decomposition (`6,271` tok sample). on Problem `9` (gold `809`), baseline got `4/8` vs `v3 step-30` `7/8`. on Problem `26`, `14B` got `8/8` while every `1.7B` run got `0/8` (`pass@8` stayed flat at `76.7%`).

## Modal billing breakdown (exact metered costs)

pulled directly from `modal billing report --show-resources --json` for the `judge-me-please` environment across all 37 apps:

| bucket | apps | metered cost |
| :--- | :---: | :---: |
| training runs (v1 \$3.05, v1 cancelled \$0.88, v2 \$5.41, v3 sanity \$1.05, v3 60-step \$23.82, 1-prompt \$11.21) | 6 | **\$45.41** |
| 32K `n=8` evals (\$3.46 to \$5.25 each) | 7 | **\$30.51** |
| 16K evals (four `n=2` runs \$2.38 + seven `n=8` runs \$13.35) | 11 | **\$15.73** |
| early smoke tests, baselines & 5-step sanity | 13 | **\$5.41** |
| **total (\$94.66 A100-80GB + \$1.47 CPU + \$0.88 RAM + \$0.05 egress)** | **37** | **\$97.06** |

reaching the `50.4%` peak at step 30 on 2x `A100-80GB` is half of the \$23.82 60-step run (~**\$12 of training compute** plus ~\$4 for a 32K `n=8` eval).

## repo layout

```text
judge-me-please/
├── README.md                              # full experiment log, traps, results, costs & cli guide
├── modal_app.py                           # modal image, persistent volume (/vol), 2x A100 & eval cli (--spawn)
├── pyproject.toml / uv.lock               # reproducible uv environment (python 3.11)
├── src/
│   ├── pg_opd_trainer.py                  # PGOPDTrainer (sampled-token reverse KL + stop-grad advantage)
│   ├── train_track_a.py                   # track a v3: 2-GPU vllm_mode="server", 12K rollouts, 50/50 mix
│   ├── train_one_prompt.py                # standalone 1-prompt PG-OPD ablation (single calculus limit)
│   └── train_smoke.py                     # legacy 20-step smoke test
├── eval/
│   ├── __init__.py
│   └── eval_math.py                       # batched vLLM eval (AIME'24/25, MATH-500) + strip_thinking() + math-verify
├── analysis/
│   └── analyze_evals.py                   # paired bootstrap stats, trace picker & chart generator
└── docs/
    ├── paired_stats_report.md             # full 32K verification table, bootstrap CIs & 30-problem counts
    ├── trace_candidates.md                # side-by-side Problem 27 & Problem 9 traces
    └── blog_assets/
        ├── fig1_16k_vs_32k_reversal.png
        ├── fig2_32k_leaderboard.png
        └── fig3_raw_outcomes_stacked.png
```

## running it

run Track A v3 training detached on 2x `A100-80GB` (local client exits immediately after spawning):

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

run the standalone 1-prompt OPD ablation detached:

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

run AIME'24 `n=8` eval at `32K` on a saved LoRA adapter:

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

download eval JSONLs from the Modal volume and regenerate all stats, traces, and charts locally (CPU-only):

```bash
mkdir -p ./evals_local
uv run modal volume get opd-cache evals ./evals_local
uv run --with numpy --with matplotlib python analysis/analyze_evals.py --eval-dir evals_local/evals
```

## what's next & links

next up for part 2 is testing hybrid `PG-OPD + GRPO` (mixing dense teacher token supervision with sparse outcome rewards) to see if i can push `pass@8` past `76.7%` and keep rollout length under control when the student gets stuck.

- blog post: [jayshukla.bearblog.dev/judge-me-please-on-policy-distillation](https://jayshukla.bearblog.dev/judge-me-please-on-policy-distillation/)
- github: [jaxhaxmax](https://github.com/jaxhaxmax)
- x / twitter: [@\_jazhaz\_](https://x.com/_jazhaz_)
