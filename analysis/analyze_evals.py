import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


RUNS_32K = [
    ("1.7B Baseline", "aime_think_baseline_32k_n8", "#64748b"),
    ("1-Prompt\nStep-10", "aime24_think_one_prompt_step10_32k_n8", "#f59e0b"),
    ("1-Prompt\nStep-20", "aime24_think_one_prompt_step20_32k_n8", "#d97706"),
    ("1-Prompt\nStep-30", "aime24_think_one_prompt_step30_32k_n8", "#b45309"),
    ("v3 Step-30\n(Full Data)", "aime_think_track_a_v3_step30_32k_n8", "#0d9488"),
    ("v3 Step-60\n(Final)", "aime24_think_track_a_v3_step60_32k_n8", "#0f766e"),
    ("14B Teacher", "aime24_think_teacher_14b_32k_n8", "#4f46e5"),
]

COMPARISONS = [
    ("1-Prompt Step-10 vs Baseline", "aime_think_baseline_32k_n8", "aime24_think_one_prompt_step10_32k_n8"),
    ("1-Prompt Step-20 vs Baseline", "aime_think_baseline_32k_n8", "aime24_think_one_prompt_step20_32k_n8"),
    ("1-Prompt Step-30 vs Baseline", "aime_think_baseline_32k_n8", "aime24_think_one_prompt_step30_32k_n8"),
    ("v3 Step-30 vs Baseline", "aime_think_baseline_32k_n8", "aime_think_track_a_v3_step30_32k_n8"),
    ("v3 Step-60 vs Baseline", "aime_think_baseline_32k_n8", "aime24_think_track_a_v3_step60_32k_n8"),
    ("v3 Step-30 vs 1-Prompt Step-10", "aime24_think_one_prompt_step10_32k_n8", "aime_think_track_a_v3_step30_32k_n8"),
    ("v3 Step-30 vs 1-Prompt Step-30", "aime24_think_one_prompt_step30_32k_n8", "aime_think_track_a_v3_step30_32k_n8"),
    ("v3 Step-30 vs v3 Step-60", "aime24_think_track_a_v3_step60_32k_n8", "aime_think_track_a_v3_step30_32k_n8"),
]


def parse_record(row: dict) -> dict:
    """Map a flattened eval_math.py rollout record to the canonical analysis schema."""
    return {
        "problem_id": str(row.get("problem_id", row.get("problem_idx", row.get("idx", row.get("id"))))),
        "problem": row.get("problem", row.get("prompt", "")),
        "gold": str(row.get("gold", row.get("answer", row.get("ground_truth", "")))),
        "correct": bool(row.get("correct", row.get("is_correct", False))),
        "has_boxed": bool(row.get("has_boxed", row.get("boxed", False))),
        "finished_thinking": bool(row.get("finished_thinking", False)),
        "clipped": bool(row.get("clipped", row.get("truncated", False))),
        "tokens": int(row.get("tokens", row.get("completion_tokens", row.get("num_tokens", 0)))),
        "extracted": row.get("extracted", row.get("pred", None)),
        "text": row.get("raw_response", row.get("completion", row.get("response", row.get("final_response", "")))),
    }


def load_run(eval_dir: Path, tag: str) -> tuple[dict, list[dict]]:
    summary_path = eval_dir / f"{tag}_summary.json"
    details_path = eval_dir / f"{tag}_details.jsonl"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    records = []
    for prob_idx, line in enumerate(details_path.read_text(encoding="utf-8").splitlines()):
        if not line.strip():
            continue
        prob_row = json.loads(line)
        samples = prob_row.get("samples")
        if isinstance(samples, list):
            for sample in samples:
                merged = {
                    "problem_id": str(prob_idx + 1),
                    "problem": prob_row.get("problem", ""),
                    "gold": prob_row.get("gold", ""),
                    **sample,
                }
                records.append(parse_record(merged))
        else:
            prob_row.setdefault("problem_id", str(prob_idx + 1))
            records.append(parse_record(prob_row))
    return summary, records


def discover_baseline_16k(eval_dir: Path) -> str | None:
    for p in sorted(eval_dir.glob("*_summary.json")):
        s = json.loads(p.read_text(encoding="utf-8"))
        if (
            s.get("benchmark") == "aime24"
            and s.get("model_name") == "Qwen/Qwen3-1.7B"
            and s.get("lora_path") in (None, "", "None")
            and s.get("enable_thinking") is True
            and s.get("max_tokens") == 16384
            and s.get("n_samples") == 8
        ):
            return s.get("tag", p.name.replace("_summary.json", ""))
    return None


def summarize_records(records: list[dict]) -> dict:
    n = len(records)
    by_prob = defaultdict(list)
    for r in records:
        by_prob[r["problem_id"]].append(r)

    correct = sum(r["correct"] for r in records)
    boxed = sum(r["has_boxed"] for r in records)
    wrong_boxed = sum((r["has_boxed"] and not r["correct"]) for r in records)
    unboxed = sum((not r["has_boxed"]) for r in records)
    clipped = sum(r["clipped"] for r in records)
    pass_k = sum(any(r["correct"] for r in grp) for grp in by_prob.values()) / len(by_prob)
    mean_tok = float(np.mean([r["tokens"] for r in records]))
    return {
        "n": n,
        "n_probs": len(by_prob),
        "avg": correct / n,
        "pass_k": pass_k,
        "correct": correct,
        "boxed": boxed,
        "wrong_boxed": wrong_boxed,
        "unboxed": unboxed,
        "clipped": clipped,
        "boxed_rate": boxed / n,
        "acc_given_boxed": (correct / boxed) if boxed else 0.0,
        "clipped_ratio": clipped / n,
        "mean_tokens": mean_tok,
        "by_prob": by_prob,
    }


def paired_bootstrap(base_probs: np.ndarray, cand_probs: np.ndarray, n_boot: int = 10000, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    diffs = cand_probs - base_probs
    obs = float(diffs.mean())
    p = len(diffs)
    idx = rng.integers(0, p, size=(n_boot, p))
    boot = diffs[idx].mean(axis=1)
    ci_lo, ci_hi = np.percentile(boot, [2.5, 97.5])
    # Centered two-sided bootstrap p-value with +1 continuity correction
    p_two = float((np.sum(np.abs(boot - obs) >= abs(obs)) + 1) / (n_boot + 1))
    p_le0 = float(np.mean(boot <= 0.0))
    se = float(diffs.std(ddof=1) / math.sqrt(p))
    return {
        "delta": obs,
        "se": se,
        "ci_lo": float(ci_lo),
        "ci_hi": float(ci_hi),
        "p_two": p_two,
        "p_le0": p_le0,
        "wins": int(np.sum(diffs > 0)),
        "losses": int(np.sum(diffs < 0)),
        "ties": int(np.sum(diffs == 0)),
    }


def excerpt(text: str, head: int = 1000, tail: int = 1200) -> str:
    if len(text) <= head + tail + 80:
        return text
    return f"{text[:head]}\n\n[... truncated {len(text) - head - tail} chars ...]\n\n{text[-tail:]}"


def setup_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })


def plot_fig1_reversal(stats_16k: dict, stats_32k: dict, out_dir: Path):
    items = [
        ("1.7B Baseline", "base"),
        ("v3 Step-30", "s30"),
        ("v3 Step-60", "s60"),
    ]
    labels = [x[0] for x in items]
    v16 = [100 * stats_16k[k]["avg"] for _, k in items]
    v32 = [100 * stats_32k[k]["avg"] for _, k in items]
    c16 = [100 * stats_16k[k]["clipped_ratio"] for _, k in items]
    c32 = [100 * stats_32k[k]["clipped_ratio"] for _, k in items]

    x = np.arange(len(labels))
    w = 0.35
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.4))

    b1 = ax1.bar(x - w/2, v16, w, label="16K Max Tokens", color="#94a3b8")
    b2 = ax1.bar(x + w/2, v32, w, label="32K Max Tokens", color="#0d9488")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2, h + 1.0, f"{h:.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylim(0, 62)
    ax1.set_ylabel("AIME'24 avg@8 (%)")
    ax1.set_title("Eval Ceiling Reversal: 16K vs. 32K")
    ax1.set_axisbelow(True)
    ax1.legend(frameon=False)

    d1 = ax2.bar(x - w/2, c16, w, label="16K Max Tokens", color="#cbd5e1")
    d2 = ax2.bar(x + w/2, c32, w, label="32K Max Tokens", color="#f97316")
    for bars in (d1, d2):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2, h + 1.2, f"{h:.1f}%", ha="center", va="bottom", fontsize=9)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylim(0, 74)
    ax2.set_ylabel("Clipped Rollouts (%)")
    ax2.set_title("Truncation Collapsed Under 32K")
    ax2.set_axisbelow(True)
    ax2.legend(frameon=False)

    fig.suptitle("Why 16K Eval Masked Step-60 Distillation Gains (AIME'24, n=8)", fontsize=12, fontweight="bold", y=1.02)
    plt.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(out_dir / f"fig1_16k_vs_32k_reversal.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_fig2_leaderboard(loaded: dict, out_dir: Path):
    labels = [x[0] for x in RUNS_32K]
    tags = [x[1] for x in RUNS_32K]
    colors = [x[2] for x in RUNS_32K]
    avgs = [100 * loaded[t]["avg"] for t in tags]
    toks = [loaded[t]["mean_tokens"] / 1000.0 for t in tags]

    base_avg = avgs[0]
    teach_avg = avgs[-1]
    gap = teach_avg - base_avg

    x = np.arange(len(labels))
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10.5, 7.2), gridspec_kw={"height_ratios": [1.3, 1.0]}, sharex=True)

    bars = ax1.bar(x, avgs, color=colors, width=0.66)
    ax1.axhline(base_avg, color="#64748b", linestyle="--", linewidth=1.1, alpha=0.7)
    ax1.axhline(teach_avg, color="#4f46e5", linestyle="--", linewidth=1.1, alpha=0.7)
    for i, bar in enumerate(bars):
        h = bar.get_height()
        if 0 < i < len(bars) - 1:
            closed = 100 * (h - base_avg) / gap
            txt = f"{h:.1f}%\n({closed:.0f}% gap)"
        else:
            txt = f"{h:.1f}%"
        ax1.text(bar.get_x() + bar.get_width()/2, h + 1.2, txt, ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax1.set_ylim(0, 95)
    ax1.set_ylabel("AIME'24 avg@8 (%)")
    ax1.set_title("AIME'24 32K Leaderboard (n=8, 240 Rollouts per Model)", fontsize=12, fontweight="bold")
    ax1.set_axisbelow(True)

    bars2 = ax2.bar(x, toks, color=colors, width=0.66, alpha=0.88)
    for bar in bars2:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2, h + 0.35, f"{h:.1f}K", ha="center", va="bottom", fontsize=8.5)
    ax2.set_ylim(0, 24.5)
    ax2.set_ylabel("Mean Completion Tokens (K)")
    ax2.set_title("The Length Paradox: Distilling from a Shorter Teacher (13.7K) Lengthened the Student", fontsize=10.5)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_axisbelow(True)

    plt.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(out_dir / f"fig2_32k_leaderboard.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_fig3_outcomes(loaded: dict, out_dir: Path):
    labels = [x[0].replace("\n", " ") for x in RUNS_32K]
    tags = [x[1] for x in RUNS_32K]

    corr = np.array([loaded[t]["correct"] for t in tags])
    wbox = np.array([loaded[t]["wrong_boxed"] for t in tags])
    unbx = np.array([loaded[t]["unboxed"] for t in tags])
    prec = np.array([100 * loaded[t]["acc_given_boxed"] for t in tags])

    y = np.arange(len(labels))[::-1]
    fig, ax = plt.subplots(figsize=(10.2, 4.8))

    ax.barh(y, corr, color="#0d9488", label="Correct (\\boxed{})", height=0.62)
    ax.barh(y, wbox, left=corr, color="#ef4444", alpha=0.85, label="Wrong Boxed", height=0.62)
    ax.barh(y, unbx, left=corr + wbox, color="#cbd5e1", label="Unboxed / Clipped", height=0.62)

    for yi, c, w, u, p in zip(y, corr, wbox, unbx, prec):
        if c >= 18:
            ax.text(c / 2, yi, str(c), ha="center", va="center", color="white", fontsize=9, fontweight="bold")
        if w >= 18:
            ax.text(c + w / 2, yi, str(w), ha="center", va="center", color="white", fontsize=9, fontweight="bold")
        if u >= 18:
            ax.text(c + w + u / 2, yi, str(u), ha="center", va="center", color="#334155", fontsize=9)
        ax.text(244, yi, f"Acc | boxed: {p:.1f}%", ha="left", va="center", fontsize=8.8, color="#1e293b")

    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlim(0, 298)
    ax.set_xlabel("Rollout Count (out of 240)")
    ax.set_title("Raw Outcome Breakdown at 32K: More Correct Answers, Fewer Wrong Boxed", fontsize=11.5, fontweight="bold")
    ax.set_axisbelow(True)
    ax.legend(loc="upper center", bbox_to_anchor=(0.42, -0.14), ncol=3, frameon=False)

    plt.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(out_dir / f"fig3_raw_outcomes_stacked.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)


def pick_traces(loaded: dict, out_path: Path):
    base_tag = "aime_think_baseline_32k_n8"
    v3_tag = "aime_think_track_a_v3_step30_32k_n8"
    t14_tag = "aime24_think_teacher_14b_32k_n8"

    prob_ids = sorted(loaded[base_tag]["by_prob"].keys(), key=lambda s: int(s) if s.isdigit() else s)
    candidates = []
    for pid in prob_ids:
        bg = loaded[base_tag]["by_prob"][pid]
        vg = loaded[v3_tag]["by_prob"][pid]
        tg = loaded[t14_tag]["by_prob"][pid]
        bc = sum(r["correct"] for r in bg)
        vc = sum(r["correct"] for r in vg)
        tc = sum(r["correct"] for r in tg)
        if vc - bc >= 3:
            v_ok = sorted([r for r in vg if r["correct"]], key=lambda r: r["tokens"])
            b_bad = sorted([r for r in bg if not r["correct"]], key=lambda r: (r["clipped"], r["tokens"]))
            t_ok = sorted([r for r in tg if r["correct"]], key=lambda r: r["tokens"])
            candidates.append((vc - bc, -v_ok[0]["tokens"], pid, bc, vc, tc, b_bad[0], v_ok[0], t_ok[0] if t_ok else None))

    candidates.sort(reverse=True)
    lines = ["# Candidate Side-by-Side Traces (v3 Step-30 vs. 1.7B Baseline)\n"]
    for rank, (gain, _, pid, bc, vc, tc, b_rec, v_rec, t_rec) in enumerate(candidates[:5], 1):
        lines.append(f"## #{rank} — Problem `{pid}` (Base {bc}/8 → v3 Step-30 {vc}/8 | 14B {tc}/8 | Gain +{gain}/8)\n")
        lines.append(f"**Gold Answer:** `{v_rec['gold']}`\n")
        lines.append(f"**Problem:**\n\n{v_rec['problem']}\n")
        lines.append(f"### Baseline Sample (correct={b_rec['correct']}, clipped={b_rec['clipped']}, boxed={b_rec['extracted']}, tokens={b_rec['tokens']})\n```\n{excerpt(b_rec['text'])}\n```\n")
        lines.append(f"### v3 Step-30 Sample (correct={v_rec['correct']}, clipped={v_rec['clipped']}, boxed={v_rec['extracted']}, tokens={v_rec['tokens']})\n```\n{excerpt(v_rec['text'])}\n```\n")
        if t_rec:
            lines.append(f"### 14B Teacher Sample (tokens={t_rec['tokens']})\n```\n{excerpt(t_rec['text'], 600, 700)}\n```\n")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-dir", type=Path, default=Path("evals_local"))
    parser.add_argument("--out-dir", type=Path, default=Path("analysis_out"))
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    setup_style()

    loaded = {}
    md = ["# Paired Stats & Verification Report (AIME'24, n=8)\n"]
    md.append("## 1. Master 32K Verification Table\n")
    md.append("| Model | avg@8 | pass@8 | Correct | Wrong Boxed | Unboxed (Clipped) | Acc given boxed | Mean Tokens | Summary Match |")
    md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

    for label, tag, _ in RUNS_32K:
        summary, recs = load_run(args.eval_dir, tag)
        st = summarize_records(recs)
        loaded[tag] = st
        s_avg = float(summary.get("avg@8", summary.get("avg", st["avg"])))
        match = "OK" if abs(st["avg"] - s_avg) <= 1e-3 else f"DIFF ({s_avg:.4f})"
        md.append(
            f"| {label.replace(chr(10), ' ')} | {100*st['avg']:.1f}% | {100*st['pass_k']:.1f}% | "
            f"{st['correct']}/{st['n']} | {st['wrong_boxed']} | {st['unboxed']} ({st['clipped']}) | "
            f"{100*st['acc_given_boxed']:.1f}% | {st['mean_tokens']:,.1f} | {match} |"
        )

    md.append("\n## 2. Paired Problem-Level Bootstrap (30 Problems, 10,000 Resamples)\n")
    md.append("| Comparison | Delta (pts) | SE (pts) | 95% CI (pts) | W / L / T | Two-sided p | P(delta <= 0) |")
    md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")

    for name, base_t, cand_t in COMPARISONS:
        b_map = loaded[base_t]["by_prob"]
        c_map = loaded[cand_t]["by_prob"]
        keys = sorted(b_map.keys(), key=lambda s: int(s) if s.isdigit() else s)
        assert set(keys) == set(c_map.keys()), f"Problem ID mismatch: {base_t} vs {cand_t}"
        b_arr = np.array([np.mean([r["correct"] for r in b_map[k]]) for k in keys])
        c_arr = np.array([np.mean([r["correct"] for r in c_map[k]]) for k in keys])
        res = paired_bootstrap(b_arr, c_arr)
        md.append(
            f"| {name} | {100*res['delta']:+.2f} | {100*res['se']:.2f} | "
            f"[{100*res['ci_lo']:+.2f}, {100*res['ci_hi']:+.2f}] | "
            f"{res['wins']} / {res['losses']} / {res['ties']} | {res['p_two']:.4f} | {res['p_le0']:.4f} |"
        )

    base_st = loaded["aime_think_baseline_32k_n8"]
    md.append("\n## 3. Worst-Case Survivorship Bias Check (vs. Baseline 223 Boxed)\n")
    for label, tag, _ in RUNS_32K[1:-1]:
        st = loaded[tag]
        denom = max(base_st["boxed"], st["boxed"])
        wc = st["correct"] / denom
        md.append(f"- **{label.replace(chr(10), ' ')}:** {st['correct']}/{denom} = **{100*wc:.1f}%** vs. Baseline **{100*base_st['acc_given_boxed']:.1f}%**")

    # Problem-level table
    md.append("\n## 4. Per-Problem Correct Counts (out of 8)\n")
    short_tags = [
        ("Base", "aime_think_baseline_32k_n8"),
        ("1P-10", "aime24_think_one_prompt_step10_32k_n8"),
        ("1P-30", "aime24_think_one_prompt_step30_32k_n8"),
        ("v3-30", "aime_think_track_a_v3_step30_32k_n8"),
        ("v3-60", "aime24_think_track_a_v3_step60_32k_n8"),
        ("14B", "aime24_think_teacher_14b_32k_n8"),
    ]
    md.append("| Prob | " + " | ".join(h for h, _ in short_tags) + " | v3-30 - Base |")
    md.append("| :---: | " + " | ".join(":---:" for _ in short_tags) + " | :---: |")
    keys = sorted(base_st["by_prob"].keys(), key=lambda s: int(s) if s.isdigit() else s)
    for k in keys:
        vals = [sum(r["correct"] for r in loaded[t]["by_prob"][k]) for _, t in short_tags]
        delta = vals[3] - vals[0]
        md.append(f"| {k} | " + " | ".join(str(v) for v in vals) + f" | {delta:+d} |")

    report = "\n".join(md) + "\n"
    (args.out_dir / "paired_stats_report.md").write_text(report, encoding="utf-8")
    print(report)

    # Plots
    b16_tag = discover_baseline_16k(args.eval_dir)
    if b16_tag:
        s16 = {
            "base": summarize_records(load_run(args.eval_dir, b16_tag)[1]),
            "s30": summarize_records(load_run(args.eval_dir, "aime_think_track_a_v3_step30_n8")[1]),
            "s60": summarize_records(load_run(args.eval_dir, "aime_think_track_a_v3_step60_n8")[1]),
        }
        s32 = {
            "base": loaded["aime_think_baseline_32k_n8"],
            "s30": loaded["aime_think_track_a_v3_step30_32k_n8"],
            "s60": loaded["aime24_think_track_a_v3_step60_32k_n8"],
        }
        plot_fig1_reversal(s16, s32, args.out_dir)
    else:
        print("WARN: Could not auto-discover 16K Baseline tag; skipping fig1.")

    plot_fig2_leaderboard(loaded, args.out_dir)
    plot_fig3_outcomes(loaded, args.out_dir)
    pick_traces(loaded, args.out_dir / "trace_candidates.md")
    print(f"\nSaved outputs to {args.out_dir.resolve()}")


if __name__ == "__main__":
    main()
