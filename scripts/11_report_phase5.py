"""Build the execution report from the measured Phase 5 artifacts."""
import json
from collections import Counter
from datetime import datetime
from importlib import import_module
from pathlib import Path
from zoneinfo import ZoneInfo

audit = import_module("11_audit_phase5")
ROOT, OUT = audit.ROOT, audit.OUT
DOC = ROOT / "docs" / "12_Resultados_Fase5.md"
LOCAL = ZoneInfo("America/Sao_Paulo")


def read(name):
    path = OUT / name
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def time_local(stamp):
    return datetime.fromisoformat(stamp).astimezone(LOCAL).strftime("%d/%m %H:%M:%S")


def f(value, n=2):
    return f"{value:.{n}f}".replace(".", ",")


def online_report(analysis):
    lines = []
    if not analysis:
        return ["A medição online ainda não gerou uma análise com pares completos.", ""]
    config = analysis["manifest"]["configuration"]
    lines += [
        "Latência ponta a ponta, incluindo extração, decisão e voto. Cada linha usa as mesmas questões "
        "daquela base. A coleta valida a identidade das continuações compartilháveis dos braços 2×2.",
        "",
        "| Base | Método | Acertos | Tokens médios | Latência média (s) | p50 (s) | p95 (s) | Pico alocado (MiB) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for base, rows in analysis["dataset"].items():
        for method, row in rows.items():
            lines.append(f"| {base} | {method} | {row['correct']}/{row['n']} | {f(row['tokens_mean'], 1)}"
                         f" | {f(row['latency_mean_s'])} | {f(row['latency_p50_s'])} |"
                         f" {f(row['latency_p95_s'])} | {f(row['peak_allocated_MiB'], 1)} |")
    lines += ["", f"Métodos e alias da política congelada estão no [manifesto online]"
              f"(../results/phase5/online_manifest.json). Braços medidos: {', '.join(config['methods'])}.", ""]
    for base, rows in analysis["dataset"].items():
        for method, row in rows.items():
            if method == "consensus2":
                continue
            paired = row["paired"]["consensus2"]
            lo, hi = map(f, paired["paired_95_latency_ratio"])
            lines.append(f"- {base} · `{method}` frente ao consenso. Razão de latências "
                         f"{f(paired['latency_ratio'])} (IC 95% {lo}–{hi}). "
                         f"{paired['gained']} acertos ganhos e {paired['lost']} perdidos.")
    return lines + ["", "[Registros pareados](../results/phase5/observations.jsonl) · "
                    "[Intervalos e métricas](../results/phase5/online_analysis.json) · "
                    "[Figura de latência e acurácia](../results/phase5/figures/latencia_acuracia_online.pdf)", ""]


def main():
    stages = list(audit.records(OUT / "execution.jsonl"))
    audits = list(audit.records(OUT / "audits.jsonl"))
    coverage = Counter((r["dataset"], r["split"]) for name in ("dev_traces.jsonl", "replay_traces.jsonl")
                       for r in audit.records(OUT / name))
    allocation = read("allocation.json")
    lines = ["# Fase 5 · Resultados da execução", "",
             "[Protocolo](10_Proposta_Fase5_Treinamento_Controlador_de_Orcamento.md) · "
             "[Diário](11_Diario_Fase5.md) · [Manifesto de perguntas](../results/phase5/split_manifest.json)",
             "", "## Cobertura e integridade", "",
             "| Base | Treino novo | Calibração nova | Avaliação por replay |", "| --- | ---: | ---: | ---: |"]
    for base in ("gsm8k", "math"):
        values = " | ".join(str(coverage[(base, split)]) for split in ("train", "calibration", "holdout"))
        lines.append(f"| {base} | {values} |")
    if allocation:
        lines += ["", f"O tamanho online foi fixado em {allocation['n_online_per_dataset']} por base "
                  "com base na vazão do desenvolvimento. "
                  "[Alocação registrada](../results/phase5/allocation.json)."]
    if audits:
        errors = sum(bool(row["errors"]) for row in audits)
        lines += ["", f"Foram registradas {len(audits)} inspeções, {errors} com alertas no momento da inspeção. "
                  "[Auditorias](../results/phase5/audits.jsonl).", "",
                  "| Horário de Brasília | Perguntas de desenvolvimento | Replay | Online completo | Alertas |",
                  "| --- | ---: | ---: | ---: | --- |"]
        for row in audits:
            count = row.get("completed", {})
            n_dev = sum(n for k, n in count.items() if not k.endswith("/holdout"))
            n_holdout = sum(n for k, n in count.items() if k.endswith("/holdout"))
            warnings = ", ".join(row["errors"]) or "0"
            lines.append(f"| {time_local(row['utc'])} | {n_dev} | {n_holdout}"
                         f" | {row.get('online_complete_rows', 0)} | {warnings.replace('|', '/')} |")
    lines += ["", "## Avaliação por replay", ""]
    replay = read("replay_summary.json")
    if replay:
        frozen = read("frozen_policy.json")
        reason = frozen.get("selection_reason", "")
        method = replay["selected"]["method"]
        lines += [f"Política escolhida na calibração: `{method}`. {reason}", "",
                  f"SHA-256 do arquivo congelado: `{replay['policy_sha256']}`.", "",
                  "[Ajuste e seleção](../results/phase5/development_report.json) · "
                  "[Política congelada](../results/phase5/frozen_policy.json)", ""]
        lines += [
            "| Base | Método | Acurácia (%) | Tokens médios | Acertos ganhos / perdidos vs. consenso |",
            "| --- | --- | ---: | ---: | ---: |",
        ]
        for base, group in replay["datasets"].items():
            for method, row in group["methods"].items():
                paired = row["vs_consensus2"]
                lines.append(f"| {base} | {method} | {f(row['accuracy'] * 100)} | {f(row['mean_tokens'], 1)} "
                             f"| {paired['gains']} / {paired['losses']} |")
        lines += ["", "[Resultados por método e intervalos pareados](../results/phase5/replay_summary.json).", ""]
        for base, group in replay["datasets"].items():
            if base == "overall":
                continue
            row = group["methods"]["selected"]
            paired = row["vs_consensus2"]
            games = row["vs_one_valid"]
            lines.append(f"- {base} · {group['n']} questões. Economia de tokens frente ao consenso "
                         f"{f(100 * (1 - paired['token_ratio']))}% e frente à primeira candidata "
                         f"quando as respostas não discordam {f(100 * (1 - games['token_ratio']))}%. "
                         f"Contra o consenso, {paired['gains']} acertos ganhos e {paired['losses']} perdidos. "
                         f"Probabilidade máxima conservadora de perder acerto: "
                         f"{f(100 * paired['loss_upper_97_5'])}% (limite unilateral de 97,5%).")
        sizes, gained, lost = import_module("11_plot_phase5_replay").replay_figures()
        lines += ["", "| Primeira dupla | Base | Questões | Acertos recuperados com mais duas | Acertos perdidos |",
                  "| --- | --- | ---: | ---: | ---: |"]
        for (base, state), total in sorted(sizes.items()):
            lines.append(f"| {state} | {base} | {total} | {gained[base, state]} | {lost[base, state]} |")
        lines += ["", "[Figura de acurácia e custo](../results/phase5/figures/acuracia_custo_replay.pdf) · "
                  "[Figura de ganhos e perdas](../results/phase5/figures/ganhos_perdas_segundo_lote.pdf)."]
    else:
        lines.append("A etapa ainda não gerou o resumo de replay.")
    lines += ["", "## Medição online", "", *online_report(read("online_analysis.json")), "## Horários de execução", ""]
    for row in stages:
        status = f" · código de saída {row['exit_code']}" if "exit_code" in row else ""
        lines.append(f"- {time_local(row['utc'])} · {row['stage']}{status}")
    DOC.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(DOC)


if __name__ == "__main__":
    main()
