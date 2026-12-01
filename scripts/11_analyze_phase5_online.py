"""Score the frozen, paired online benchmark and plot the measured tradeoffs."""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import beta

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.phase5_policy import score
from importlib import import_module

records = import_module("scripts.11_audit_phase5").records
OUT = ROOT / "results" / "phase5"
REPS = 10000
SEED = 151
REFERENCE = "consensus2"


def percentile(values):
    return np.quantile(values, [0.025, 0.975]).tolist()


def compare_online(results, reference, indexes):
    a, b = (np.array([x["correct"] for x in group], dtype=int) for group in (results, reference))
    t, u = (np.array([x["elapsed_sec"] for x in group]) for group in (results, reference))
    k, j = (np.array([x["tokens"] for x in group]) for group in (results, reference))
    lost = int(np.sum(a < b))
    gained = int(np.sum(a > b))
    n = len(a)
    return {"delta_accuracy_pp": float((a - b).mean() * 100),
            "paired_95_accuracy_pp": percentile((a - b)[indexes].mean(axis=1) * 100),
            "gained": gained, "lost": lost,
            "lost_upper97_5_pct": float(beta.ppf(0.975, lost + 1, n - lost) * 100) if lost < n else 100.0,
            "latency_ratio": float(t.mean() / u.mean()),
            "paired_95_latency_ratio": percentile(t[indexes].sum(axis=1) / u[indexes].sum(axis=1)),
            "token_ratio": float(k.sum() / j.sum()),
            "paired_95_token_ratio": percentile(k[indexes].sum(axis=1) / j[indexes].sum(axis=1))}


def summarize(groups):
    result = {}
    for dataset, data in sorted(groups.items()):
        methods = list(data[0]["methods"])
        by_method = {m: [row["methods"][m] for row in data] for m in methods}
        indexes = np.random.default_rng(SEED).integers(0, len(data), (REPS, len(data)))
        rows = {}
        for m, items in by_method.items():
            times = np.array([r["elapsed_sec"] for r in items])
            correct = np.array([r["correct"] for r in items], dtype=float)
            rows[m] = {"n": len(items), "correct": int(correct.sum()),
                       "accuracy_pct": float(correct.mean() * 100),
                       "accuracy_pct_95": percentile(correct[indexes].mean(axis=1) * 100),
                       "tokens_mean": float(np.mean([r["tokens"] for r in items])),
                       "second_batch_rate": float(np.mean([len(r["batch_sizes"]) > 1 for r in items])),
                       "no_answer": sum(r["pred"] is None for r in items),
                       "latency_mean_s": float(times.mean()), "latency_p50_s": float(np.median(times)),
                       "latency_p95_s": float(np.quantile(times, 0.95)),
                       "controller_mean_s": float(np.mean([r["controller_sec"] for r in items])),
                       "peak_allocated_MiB": max(r["peak_allocated_mib"] for r in items),
                       "paired": {ref: compare_online(items, by_method[ref], indexes)
                                  for ref in (REFERENCE, "sc4_2x2", "sc4_4x1")}}
        result[dataset] = rows
    return result


def make_figures(result, out):
    fig, axes = plt.subplots(1, len(result), squeeze=False, figsize=(5.2 * len(result), 4.4))
    colors = dict(sc4_2x2="#16244a", sc4_4x1="#2a6995", consensus2="#758630", selected="#c3593d",
                  one_valid="#8459a2")
    for ax, (dataset, rows) in zip(axes[0], result.items()):
        for method, row in rows.items():
            lo, hi = row["accuracy_pct_95"]
            acc = row["accuracy_pct"]
            ax.errorbar(row["latency_mean_s"], acc, yerr=[[max(0, acc - lo)], [max(0, hi - acc)]],
                        fmt="o", capsize=3, label=method, color=colors.get(method))
        ax.set_title(dataset)
        ax.set(xlabel="Latência média (s/questão)", ylabel="Acurácia (%)", ylim=(0, 100))
        ax.grid(alpha=.25)
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    figdir = out / "figures"
    figdir.mkdir(exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(figdir / f"latencia_acuracia_online.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    manifest = json.loads((args.out / "online_manifest.json").read_text(encoding="utf-8"))
    raw = list(records(args.out / "observations.jsonl"))
    if not raw:
        raise ValueError("No complete online observations.")
    if len({r["question_id"] for r in raw}) != len(raw):
        raise ValueError("Duplicate online question IDs.")
    labels = {r["question_id"]: r for r in records(args.out / "labels.jsonl") if r["split"] == "holdout"}
    groups = defaultdict(list)
    expected = set(raw[0]["methods"])
    for row in raw:
        label = labels[row["question_id"]]
        if row["dataset"] != label["dataset"] or set(row["methods"]) != expected:
            raise ValueError("Inconsistent methods or split in online observations.")
        ref = row["methods"]["sc4_2x2"]["batch_sha256"]
        for method, stats in row["methods"].items():
            if method != "sc4_4x1" and stats["batch_sha256"] != ref[:len(stats["batch_sha256"])]:
                raise ValueError(f"Shared generations differ at {row['question_id']}/{method}.")
            stats["correct"] = score(stats["pred"], label["answer_gold"])
        groups[row["dataset"]].append(row)
    result = summarize(groups)
    analysis = {"dataset": result, "manifest": manifest, "bootstrap_seed": SEED, "bootstrap_reps": REPS}
    (args.out / "online_analysis.json").write_text(json.dumps(analysis, indent=2, ensure_ascii=False), encoding="utf-8")
    make_figures(result, args.out)


if __name__ == "__main__":
    main()
