"""Plot replay cost versus accuracy and gains versus losses by first-batch state."""
import json
from collections import Counter
from importlib import import_module

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

audit = import_module("11_audit_phase5")
OUT = audit.OUT
STATES = {"agree": "Duas iguais", "disagree": "Duas diferentes", "one": "Uma válida", "none": "Nenhuma válida"}
BASES = ("gsm8k", "math")
METHODS = {
    "sc4_2x2": ("SC4 2×2", "#4c5c80", "o"), "sc2": ("SC2", "#626262", "v"),
    "consensus2": ("Consenso", "#39795e", "s"), "one_valid": ("Uma válida", "#c05b39", "^"),
    "selected": ("Selecionado", "#a22ea9", "x"), "oracle_preserve_sc4": ("Oráculo", "#1d6eaa", "D"),
}


def save(fig, stem):
    directory = OUT / "figures"
    directory.mkdir(exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(directory / f"{stem}.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)


def replay_figures():
    payload = json.loads((OUT / "replay_summary.json").read_text(encoding="utf-8"))
    by_base = payload["datasets"]
    bases = [base for base in BASES if base in by_base]
    fig, axes = plt.subplots(1, len(bases), figsize=(5.6 * len(bases), 4.0), squeeze=False)
    for ax, base in zip(axes[0], bases):
        group = by_base[base]
        methods = group["methods"]
        for name, (label, color, mark) in METHODS.items():
            if name == "selected" and payload["selected"]["method"] in METHODS:
                continue  # Its exact point already appears under the rule that was selected.
            row = methods[name]
            ax.scatter(row["mean_tokens"], 100 * row["accuracy"], label=label, color=color, marker=mark)
        ax.set_title(f"{base.upper()} · {group['n']} questões")
        ax.set(xlabel="Tokens médios por questão", ylabel="Acurácia (%)")
        ax.grid(alpha=0.25)
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    save(fig, "acuracia_custo_replay")

    rows = list(audit.records(OUT / "replay_predictions.jsonl"))
    sizes = Counter((row["dataset"], row["first_state"]) for row in rows)
    gains = Counter((row["dataset"], row["first_state"]) for row in rows if row["second_batch_benefit"])
    losses = Counter((row["dataset"], row["first_state"]) for row in rows if row["second_batch_harm"])
    fig, axes = plt.subplots(1, len(bases), figsize=(5.6 * len(bases), 4.0), squeeze=False)
    positions = np.arange(len(STATES))
    for ax, base in zip(axes[0], bases):
        ax.bar(positions - 0.18, [gains[base, state] for state in STATES], 0.36,
               color="#39795e", label="Acertos recuperados")
        ax.bar(positions + 0.18, [losses[base, state] for state in STATES], 0.36,
               color="#c05b39", label="Acertos perdidos")
        ax.set_xticks(positions, [f"{label}\n(n={sizes[base, key]})" for key, label in STATES.items()],
                      fontsize=8)
        ax.set_title(base.upper())
        ax.set(ylabel="Questões cujo resultado mudou")
        ax.grid(axis="y", alpha=0.25)
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    save(fig, "ganhos_perdas_segundo_lote")
    return sizes, gains, losses


if __name__ == "__main__":
    replay_figures()
