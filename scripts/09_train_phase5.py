"""Fit and freeze the between-batch controller, or evaluate it in paired replay."""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import runpy
import sys
from collections import Counter
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import sklearn
import torch
from scipy.stats import beta
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, log_loss
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import src.phase5_policy as policy
from src.models.real_trace_policy import sha256_file

OUT = ROOT / "results/phase5"
SEEDS = (42, 101, 777, 999, 2026)
MIN_CLASS = 5
BENEFIT_THRESHOLDS = (0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.25, 0.4, 0.6)
CONFIDENCE_THRESHOLDS = (-0.5, -0.35, -0.25, -0.18, -0.12, -0.08, -0.04)
NET_THRESHOLDS = (0.0, *BENEFIT_THRESHOLDS)
PARAMETERS = {"logistic": (0.03, 0.1, 0.3, 1.0), "mlp": (0.005, 0.03)}
BASES = {"gsm8k", "math"}


@dataclass(frozen=True)
class Example:
    qid: str
    dataset: str
    split: str
    state: str
    values: np.ndarray
    confidence: float
    prediction: tuple[str | None, str | None]
    correct: tuple[bool, bool]
    tokens: tuple[int, int]

    @property
    def target(self) -> tuple[bool, bool]:
        first, full = self.correct
        return not first and full, first and not full


def records(path: Path):
    with path.open("r", encoding="utf-8") as source:
        for line in source:
            if line.strip():
                yield json.loads(line)


def read_examples(trace_path: Path, label_path: Path, splits: set[str]) -> list[Example]:
    # Index labels only for the requested partition. Read no holdout trace file during fit.
    gold_by_id = {}
    for row in records(label_path):
        if row["split"] in splits:
            qid = row["question_id"]
            if qid in gold_by_id:
                raise ValueError(f"Duplicate label {qid}")
            gold_by_id[qid] = row
    result = []
    used = set()
    for row in records(trace_path):
        if row["split"] not in splits:
            continue
        qid = row["question_id"]
        if qid in used:
            raise ValueError(f"Duplicate trace record {qid}")
        used.add(qid)
        label = gold_by_id[qid]
        if (row["dataset"], row["split"]) != (label["dataset"], label["split"]):
            raise ValueError(f"Trace and label disagree on partition: {qid}")
        traces = row["traces"]
        if len(traces) != 4:
            raise ValueError(f"Four complete trace records required: {qid}")
        if [t.get("sample_idx", i) for i, t in enumerate(traces)] != list(range(4)):
            raise ValueError(f"Unexpected trace order: {qid}")
        answers = policy.answers_for(traces)
        first = answers[:2]
        preds = (policy.vote(first)[0], policy.vote(answers)[0])
        lengths = [len(trace["token_ids"]) for trace in traces]
        dataset = "math" if row["dataset"] == "math500" else row["dataset"]
        result.append(Example(
            qid, dataset, row["split"], policy.first_state(first), policy.features(traces[:2], first),
            policy.candidate_confidence(traces[:2], first), preds,
            tuple(policy.score(answer, label["answer_gold"]) for answer in preds),
            (sum(lengths[:2]), sum(lengths)),
        ))
    return result


def write_json(path: Path, obj) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def estimator(rows: list[Example], family: str, regularizer: float, seed: int,
              columns: tuple[int, ...]) -> dict:
    x = np.array([row.values for row in rows])[:, columns]
    y = np.array([row.target for row in rows], dtype=int)
    scaler = StandardScaler().fit(x)
    x = scaler.transform(x)
    model = {"columns": list(columns), "mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist()}
    active = np.minimum(y.sum(axis=0), len(y) - y.sum(axis=0)) >= MIN_CLASS
    # Beta(1,1) shrinkage only for heads with too few events to fit.
    constants = [None if fit else float((y[:, i].sum() + 1) / (len(y) + 2))
                 for i, fit in enumerate(active)]
    if family == "logistic":
        heads = []
        for i, constant in enumerate(constants):
            if constant is not None:
                heads.append({"constant": constant})
                continue
            lr = LogisticRegression(C=regularizer, max_iter=500, random_state=seed).fit(x, y[:, i])
            heads.append({"weights": [lr.coef_.T.tolist()], "biases": [lr.intercept_.tolist()]})
        return dict(model, heads=heads, fitted_heads=active.tolist())

    torch.manual_seed(seed)
    network = torch.nn.Sequential(
        torch.nn.Linear(x.shape[1], 32), torch.nn.ReLU(), torch.nn.Linear(32, 16),
        torch.nn.ReLU(), torch.nn.Linear(16, 2),
    )
    if active.any():
        fit_x = torch.from_numpy(x).float()
        fit_y = torch.from_numpy(y).float()
        mask = torch.from_numpy(active)
        adam = torch.optim.AdamW(network.parameters(), lr=0.008, weight_decay=regularizer)
        loss_fn = torch.nn.BCEWithLogitsLoss()
        for _ in range(100):
            adam.zero_grad(set_to_none=True)
            loss_fn(network(fit_x)[:, mask], fit_y[:, mask]).backward()
            adam.step()

    linear_layers = [layer for layer in network if isinstance(layer, torch.nn.Linear)]
    return dict(model, fitted_heads=active.tolist(), parameter_count=sum(p.numel() for p in network.parameters()),
                shared={
                    "weights": [layer.weight.detach().T.tolist() for layer in linear_layers],
                    "biases": [layer.bias.detach().tolist() for layer in linear_layers],
                    "constants": constants,
                })


def prediction_metrics(y, probabilities, training_prevalence) -> dict:
    result = {}
    for i, key in enumerate(("benefit", "harm")):
        actual, expected = y[:, i], probabilities[:, i]
        if np.isscalar(training_prevalence[i]):
            base = np.full(len(y), training_prevalence[i])
        else:
            base = training_prevalence[i]
        result[key] = {
            "n": int(len(actual)), "events": int(actual.sum()), "prevalence": float(actual.mean()),
            "logloss": float(log_loss(actual, expected, labels=[0, 1])),
            "brier": float(np.mean((expected - actual) ** 2)),
            "prevalence_brier": float(np.mean((base - actual) ** 2)),
            "prevalence_logloss": float(log_loss(actual, base, labels=[0, 1])),
            "average_precision": float(average_precision_score(actual, expected)) if actual.sum() else None,
        }
    return result


def choose_estimators(train: list[Example], historical: list[Example]):
    # With no extractable answer the decision is deterministic. Those questions
    # cannot identify which eligible stops are safe and are excluded from fitting.
    train = [row for row in train if row.state != "none"]
    historical = [row for row in historical if row.state != "none"]
    if not train:
        return {}, [], {}
    targets = np.array([row.target for row in train], dtype=int)
    values = np.array([row.values for row in train])
    xcols = tuple(range(len(policy.FEATURE_NAMES)))
    both = [*train, *historical]
    count = int(targets[:, 0].sum())
    # Each question is one training row. Stratify development folds by dataset and
    # event jointly when cells are large enough, otherwise by event.
    strata = [f"{row.dataset}:{int(row.target[0])}" for row in train]
    if min(Counter(strata).values()) < 3:
        strata = targets[:, 0]
    positive_cells = min(Counter(map(int, targets[:, 0])).values())
    enough_for_cv = count >= 3 and positive_cells >= 3
    folds = list(StratifiedKFold(3, shuffle=True, random_state=SEEDS[0]).split(values, strata)) if enough_for_cv else []
    fit_models, cv_report, seed_models = {}, [], {}
    for family, regularizers in PARAMETERS.items():
        seeds = (SEEDS[0],) if family == "logistic" else SEEDS
        candidates = []
        for training_rows, mode in ((train, "new"), (both, "new_plus_history")):
            if mode == "new_plus_history" and not historical:
                continue
            for reg in regularizers:
                oof_reports = []
                for seed in seeds if folds else ():
                    oof = np.zeros_like(targets, dtype=float)
                    base = np.zeros_like(oof)
                    for fit_ids, val_ids in folds:
                        fit_examples = [train[i] for i in fit_ids]
                        if mode == "new_plus_history":
                            fit_examples.extend(historical)
                        y_train = np.array([r.target for r in fit_examples], dtype=int)
                        model = estimator(fit_examples, family, reg, seed, xcols)
                        oof[val_ids] = policy.predict(model, values[val_ids])
                        base[val_ids] = (y_train.sum(axis=0) + 1) / (len(y_train) + 2)
                    oof_reports.append(dict(seed=seed, metrics=prediction_metrics(targets, oof, base.T)))

                mean_loss = float(np.mean([run["metrics"]["benefit"]["logloss"] for run in oof_reports])) if folds else None
                minority = min(sum(row.target[0] for row in training_rows),
                               sum(not row.target[0] for row in training_rows))
                candidate = dict(
                    family=family, mode=mode, regularizer=reg, mean_oof_benefit_logloss=mean_loss,
                    seeds=oof_reports, eligible=bool(folds and minority >= MIN_CLASS), can_fit=minority >= MIN_CLASS,
                )
                cv_report.append(candidate)
                if candidate["eligible"]:
                    candidates.append(candidate)
        if candidates:
            best = min(candidates, key=lambda r: r["mean_oof_benefit_logloss"])
        else:
            # Fixed fallback for diagnostic probabilities when there are too few
            # new positive examples to validate a fitted policy for deployment.
            best = {"mode": "new_plus_history" if historical else "new", "regularizer": regularizers[0],
                    "mean_oof_benefit_logloss": None, "eligible": False}
        fit_rows = both if best["mode"] == "new_plus_history" else train
        model = estimator(fit_rows, family, best["regularizer"], SEEDS[0], xcols)
        model["training"] = {key: best[key] for key in ("mode", "regularizer", "mean_oof_benefit_logloss")}
        model["deployment_eligible"] = best["eligible"]
        fit_models[family] = model
        if family == "mlp":
            for seed in SEEDS[1:]:
                seed_models[str(seed)] = estimator(fit_rows, family, best["regularizer"], seed, xcols)
        for name, remove in policy.FEATURE_GROUPS.items():
            cols = tuple(i for i in xcols if i not in remove)
            fit_models[f"{family}_{name}"] = estimator(fit_rows, family, best["regularizer"], SEEDS[0], cols)
    return fit_models, cv_report, seed_models


def choices(rows: list[Example], spec: dict, models: dict) -> np.ndarray:
    method = spec["method"]
    probs = policy.predict(models[spec["model"]], np.array([r.values for r in rows])) if "model" in spec else None
    return np.array([
        policy.continue_from(method, row.state, row.confidence, *(probs[i] if probs is not None else (None, None)),
                             threshold=spec.get("threshold"), net_risk=spec.get("net_risk", False))
        for i, row in enumerate(rows)
    ], dtype=int)


def calibration(rows: list[Example], models: dict):
    specs = [{"method": name} for name in ("consensus2", "one_valid", "sc4_2x2", "sc2")]
    specs.extend({"method": "confidence", "threshold": threshold} for threshold in CONFIDENCE_THRESHOLDS)
    for name, model in models.items():
        if not model["fitted_heads"][0]:
            continue
        family = name.split("_", 1)[0]
        specs.extend(
            {"method": family, "threshold": threshold, "model": name}
            for threshold in BENEFIT_THRESHOLDS
        )
        if name == family and model["fitted_heads"][1]:
            specs.extend({"method": family, "threshold": t, "model": name, "net_risk": True} for t in NET_THRESHOLDS)
    data = np.array([row.correct for row in rows], dtype=bool)
    tokens = np.array([row.tokens for row in rows], dtype=int)
    index = np.arange(len(rows))
    baseline = data[index, choices(rows, {"method": "consensus2"}, models)]
    groups = {base: np.array([row.dataset == base for row in rows]) for base in sorted(BASES)}
    scans = []
    for spec in specs:
        action = choices(rows, spec, models)
        accuracy = data[index, action]
        grouped = {}
        for base, mask in groups.items():
            grouped[base] = {
                "n": int(mask.sum()), "correct": int(accuracy[mask].sum()),
                "sc4_correct": int(data[mask, 1].sum()),
                "losses_vs_consensus": int((baseline[mask] & ~accuracy[mask]).sum()),
                "gains_vs_consensus": int((~baseline[mask] & accuracy[mask]).sum()),
                "mean_tokens": float(tokens[index, action][mask].mean()),
            }
        feasible = all(r["losses_vs_consensus"] == 0 and r["correct"] >= r["sc4_correct"] for r in grouped.values())
        scans.append(dict(spec=spec, feasible=feasible, datasets=grouped,
                          mean_tokens=float(tokens[index, action].mean()), correct=int(accuracy.sum())))

    # Prefer simpler policies on equal token costs, then more observed correct
    # answers and lower risk thresholds within the same family.
    complexity = {"consensus2": 0, "one_valid": 1, "sc4_2x2": 2, "confidence": 3, "logistic": 4, "mlp": 5}

    def ordering(record):
        spec = record["spec"]
        return record["mean_tokens"], complexity.get(spec["method"], 9), -record["correct"], spec.get("threshold", 0)

    selectable = []
    for record in scans:
        spec = record["spec"]
        if not record["feasible"] or spec["method"] == "sc2" or spec.get("net_risk"):
            continue
        if "model" in spec and (spec["model"] != spec["method"] or not models[spec["model"]]["deployment_eligible"]):
            continue
        selectable.append(record)
    reason = "lowest calibration tokens among eligible policies"
    if not selectable:
        # When the strict two-comparator criteria are mutually incompatible,
        # preserve the primary comparator and record the failed fit.
        selected = {"method": "consensus2"}
        reason = "no policy met both calibration constraints; revert to consensus2"
    else:
        selected = min(selectable, key=ordering)["spec"]

    # Freeze all comparator thresholds up front. No replay outcomes enter this
    # selection. Unsupported comparators retain a cautious continuation threshold.
    frozen = {}
    for record in sorted(scans, key=ordering):
        spec = record["spec"]
        if "threshold" in spec and record["feasible"]:
            key = spec.get("model", spec["method"]) + ("_net" if spec.get("net_risk") else "")
            frozen.setdefault(key, spec)
    for key in [*models, "confidence"]:
        family = key.split("_", 1)[0]
        if family in {"logistic", "mlp"} and not models[key]["fitted_heads"][0]:
            continue
        fallback = {"method": family, "threshold": 0.0} if family != "confidence" else {
            "method": "confidence", "threshold": 1.0,
        }
        if family != "confidence":
            fallback["model"] = key
        frozen.setdefault(key, fallback)
    return selected, frozen, scans, reason


def source_hashes() -> dict:
    sources = [Path(__file__), Path(policy.__file__), ROOT / "src/utils/answer_extractor.py",
               ROOT / "src/models/real_trace_policy.py"]
    return {str(path.relative_to(ROOT)): sha256_file(path) for path in sources}


def evaluator_environment() -> dict:
    packages = {}
    for package in ("sympy", "antlr4-python3-runtime", "scipy", "numpy"):
        try:
            packages[package] = version(package)
        except PackageNotFoundError:
            packages[package] = None
    return packages


def learning_curves(train: list[Example], historical: list[Example],
                    cal: list[Example], models: dict) -> list[dict]:
    """Describe calibration Brier as the number of new training questions increases."""
    fresh = [row for row in train if row.state != "none"]
    eligible_cal = [row for row in cal if row.state != "none"]
    if not fresh or not eligible_cal:
        return []
    rng = np.random.default_rng(SEEDS[0])
    strata = {}
    for row in fresh:
        strata.setdefault((row.dataset, row.target[0]), []).append(row)
    groups = [[group[i] for i in rng.permutation(len(group))] for group in strata.values()]
    values = np.array([r.values for r in eligible_cal])
    y = np.array([r.target for r in eligible_cal])
    history = [r for r in historical if r.state != "none"]
    results = []
    for family in ("logistic", "mlp"):
        if family not in models:
            continue
        info = models[family]["training"]
        auxiliary = history if info["mode"] == "new_plus_history" else []
        for fraction in (0.25, 0.5, 0.75, 1.0):
            subset = [row for group in groups for row in group[:max(1, int(np.ceil(fraction * len(group))))]]
            data = [*subset, *auxiliary]
            y_train = np.array([r.target for r in data])
            prevalence = (y_train.sum(axis=0) + 1) / (len(y_train) + 2)
            for seed in (SEEDS[:1] if family == "logistic" else SEEDS):
                model = estimator(data, family, info["regularizer"], seed, tuple(models[family]["columns"]))
                results.append({
                    "family": family, "seed": seed, "new_fraction": fraction, "new_questions": len(subset),
                    "historical_questions": len(auxiliary), "fitted_heads": model["fitted_heads"],
                    "calibration": prediction_metrics(y, policy.predict(model, values), prevalence),
                })
    return results


def fit(out: Path, historical_dir: Path | None) -> None:
    output = out / "frozen_policy.json"
    if output.exists() or output.with_suffix(".sha256").exists():
        raise FileExistsError("A policy is already frozen. Use a separate output directory for another fit.")
    required = [out / name for name in ("dev_traces.jsonl", "labels.jsonl", "split_manifest.json",
                                       "inputs.jsonl", "collection_manifest.json")]
    manifest = json.loads(required[2].read_text(encoding="utf-8"))
    if any(sha256_file(out / key) != manifest["sha256"][key] for key in ["inputs.jsonl", "labels.jsonl"]):
        raise ValueError("Inputs or labels differ from the approved split manifest")
    with required[4].open(encoding="utf-8") as source:
        collection = json.load(source)["protocol"]
    if collection["inputs_sha256"] != manifest["sha256"]["inputs.jsonl"] or collection["batch_layout"] != [2, 2]:
        raise ValueError("Collection used the wrong frozen inputs or batch layout")
    rows = read_examples(required[0], required[1], {"train", "calibration"})
    calibration_rows = [row for row in rows if row.split == "calibration"]
    train = [row for row in rows if row.split == "train"]
    for subset, total in ((train, 48), (calibration_rows, 32)):
        if Counter(row.dataset for row in subset) != {dataset: total for dataset in BASES}:
            raise ValueError(f"Require complete planned development coverage, got {Counter(row.dataset for row in subset)}")
    historical = []
    if historical_dir:
        required.extend(historical_dir / name for name in ("traces.jsonl", "labels.jsonl"))
        historical = read_examples(required[-2], required[-1], {"train", "calibration"})
        if {row.qid for row in rows} & {row.qid for row in historical}:
            raise ValueError("Historical questions overlap new development")
    models, cv_report, mlp_seeds = choose_estimators(train, historical)
    selected, frozen_methods, screening, reason = calibration(calibration_rows, models)

    diagnostics = {}
    for label, subset in (("new_train", train), ("new_calibration", calibration_rows), ("phase4", historical)):
        diagnostics[label] = {}
        for base in sorted(BASES):
            diagnostics[label][base] = {
                state: {
                    "n": sum(r.dataset == base and r.state == state for r in subset),
                    "benefit": sum(r.dataset == base and r.state == state and r.target[0] for r in subset),
                    "harm": sum(r.dataset == base and r.state == state and r.target[1] for r in subset),
                }
                for state in ("agree", "disagree", "one", "none")
            }
    calibration_metrics = {}
    for base in sorted(BASES):
        eligible = [row for row in calibration_rows if row.dataset == base and row.state != "none"]
        if not eligible:
            continue
        values = np.array([row.values for row in eligible])
        y = np.array([row.target for row in eligible])
        base_train = np.array([r.target for r in train if r.state != "none"]).reshape(-1, 2)
        prevalence = (base_train.sum(axis=0) + 1) / (len(base_train) + 2)
        calibration_metrics[base] = {
            name: prediction_metrics(y, policy.predict(model, values), prevalence)
            for name, model in {**models, **{f"mlp_seed_{seed}": net for seed, net in mlp_seeds.items()}}.items()
        }
    config = {
        "schema": policy.POLICY_SCHEMA, "features": policy.FEATURE_NAMES,
        "feature_sha256": sha256_file(Path(policy.__file__)), "sources_sha256": source_hashes(),
        "evaluator_environment": evaluator_environment(),
        "train_files_sha256": {str(p.relative_to(ROOT) if p.is_relative_to(ROOT) else p): sha256_file(p)
                               for p in required},
        "seeds": SEEDS, "deployment_seed": SEEDS[0], "selected": selected, "selection_reason": reason,
        "frozen_methods": frozen_methods, "models": models,
        "secondary_mlp_seeds": mlp_seeds,
    }
    write_json(out / "development_report.json", {
        "diagnostics": diagnostics, "selected": selected, "selection_reason": reason, "oof_cv": cv_report,
        "calibration_candidates": screening, "calibration_prediction_metrics": calibration_metrics,
        "learning_curves": learning_curves(train, historical, calibration_rows, models),
        "estimator_fitted_heads": {name: model["fitted_heads"] for name, model in models.items()},
        "learned_models_deployment_eligible": {name: models[name]["deployment_eligible"] for name in ("logistic", "mlp") if name in models},
        "runtime": {"python": platform.python_version(), "torch": str(torch.__version__), "sklearn": sklearn.__version__,
                    "scoring": evaluator_environment()},
    })
    write_json(output, config)
    output.with_suffix(".sha256").write_text(sha256_file(output) + "\n", encoding="utf-8")
    print(f"Frozen {selected}. SHA256 {sha256_file(output)}. {reason}", flush=True)


def paired_bootstrap(current_correct, reference_correct, current_tokens, reference_tokens,
                     dataset: list[str], alpha: float, draws: int = 10000) -> dict:
    current_correct = np.asarray(current_correct, dtype=bool)
    reference_correct = np.asarray(reference_correct, dtype=bool)
    current_tokens = np.asarray(current_tokens)
    reference_tokens = np.asarray(reference_tokens)
    groups = [np.flatnonzero(np.array(dataset) == base) for base in sorted(set(dataset))]
    rng = np.random.default_rng(2468)
    indexes = np.concatenate([rng.choice(group, (draws, len(group)), replace=True) for group in groups], axis=1)
    difference = current_correct.astype(float) - reference_correct
    delta_samples = difference[indexes].mean(axis=1) * 100
    ratio = float(current_tokens.sum() / reference_tokens.sum())
    ratio_samples = current_tokens[indexes].sum(axis=1) / reference_tokens[indexes].sum(axis=1)
    n = len(current_correct)
    losses = int((~current_correct & reference_correct).sum())
    gains = int((current_correct & ~reference_correct).sum())
    upper_loss = 1.0 if losses == n else float(beta.ppf(1 - alpha, losses + 1, n - losses))
    ratio_ci = np.quantile(ratio_samples, (0.025, 0.975)).tolist()
    return {
        "delta_accuracy_pp": float(100 * difference.mean()),
        "delta_accuracy_ci95_pp": np.quantile(delta_samples, (0.025, 0.975)).tolist(),
        "token_ratio": ratio, "token_ratio_ci95": ratio_ci,
        "losses": losses, "gains": gains, "loss_upper_97_5": upper_loss, "within_2pp": upper_loss < 0.02,
        "practical_saving": ratio <= 0.95, "token_reduction_supported": ratio_ci[1] < 1,
    }


def summarize(rows: list[dict]) -> dict:
    datasets = {}
    for scope in ("gsm8k", "math", "overall"):
        subset = [row for row in rows if scope == "overall" or row["dataset"] == scope]
        if not subset:
            continue
        entries = {}
        for method in subset[0]["methods"]:
            observations = [row["methods"][method] for row in subset]
            values = {
                "accuracy": float(np.mean([r["correct"] for r in observations])),
                "mean_tokens": float(np.mean([r["tokens"] for r in observations])),
                "stopped": sum(not r["continued"] for r in observations),
                "abstentions": sum(r["prediction"] is None for r in observations),
            }
            for baseline in ("sc4_2x2", "consensus2", "one_valid"):
                ref = [row["methods"][baseline] for row in subset]
                values[f"vs_{baseline}"] = paired_bootstrap(
                    [r["correct"] for r in observations], [r["correct"] for r in ref],
                    [r["tokens"] for r in observations], [r["tokens"] for r in ref],
                    [r["dataset"] for r in subset], alpha=0.025,
                )
            entries[method] = values
        datasets[scope] = {"n": len(subset), "methods": entries}
    return datasets


def replay_phase4_controls(out: Path, prediction_rows: list[dict]) -> None:
    """Run the frozen Phase 4 GRU and first-box rule on the new trace pool."""
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer
    from src.models.real_trace_policy import load_policy

    config = json.loads((out / "collection_manifest.json").read_text(encoding="utf-8"))["protocol"]
    model_path = snapshot_download(config["model"], revision=config["revision"], local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    gru = load_policy(ROOT / "results/phase4/policy")
    legacy = runpy.run_path(str(ROOT / "scripts/06_train_real_policy.py"))
    windows = legacy["build_trace_windows"]
    simulate = legacy["simulate_question_replay"]
    labels = {row["question_id"]: row["answer_gold"] for row in records(out / "labels.jsonl")
              if row["split"] == "holdout"}
    rows_by_id = {row["question_id"]: row for row in prediction_rows}
    with torch.no_grad():
        for record in records(out / "replay_traces.jsonl"):
            qid = record["question_id"]
            current = rows_by_id[qid]
            traces = record["traces"]
            q_windows = [windows(trace, tokenizer) for trace in traces]
            lengths = [len(trace["token_ids"]) for trace in traces]
            answers = policy.answers_for(traces)
            for method in ("gru", "first_box"):
                result = simulate(q_windows, answers, lengths, method, policy=gru)
                current["methods"][f"phase4_{method}"] = {
                    "continued": result["n_traces"] == 4, "prediction": result["pred"],
                    "correct": int(policy.score(result["pred"], labels[qid])), "tokens": int(result["tokens"]),
                }


def replay(out: Path, phase4_controls: bool) -> None:
    config = policy.load_frozen(out)
    if config["evaluator_environment"] != evaluator_environment() or config["sources_sha256"] != source_hashes():
        raise ValueError("The scoring environment or source changed after freezing")
    for raw_path, checksum in config["train_files_sha256"].items():
        if sha256_file(ROOT / raw_path) != checksum:
            raise ValueError(f"Frozen input changed: {raw_path}")
    rows = read_examples(out / "replay_traces.jsonl", out / "labels.jsonl", {"holdout"})
    if not rows:
        raise ValueError("No complete holdout questions to evaluate")
    methods = {name: {"method": name} for name in ("sc4_2x2", "sc2", "consensus2", "one_valid")}
    methods.update(config["frozen_methods"])
    methods["selected"] = config["selected"]
    actions = {name: choices(rows, spec, config["models"]) for name, spec in methods.items()}
    actions["oracle_preserve_sc4"] = np.array([row.state == "none" or row.target[0] for row in rows], dtype=int)
    predictions = []
    for i, row in enumerate(rows):
        per_method = {}
        for name, run in actions.items():
            action = int(run[i])
            per_method[name] = {"continued": bool(action), "prediction": row.prediction[action],
                                "correct": int(row.correct[action]), "tokens": row.tokens[action]}
        predictions.append({
            "question_id": row.qid, "dataset": row.dataset, "first_state": row.state,
            "second_batch_benefit": int(row.target[0]), "second_batch_harm": int(row.target[1]),
            "methods": per_method,
        })
    if phase4_controls:
        replay_phase4_controls(out, predictions)
    output = out / "replay_predictions.jsonl"
    temporary = output.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8") as file:
        for row in predictions:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(temporary, output)
    datasets = summarize(predictions)
    primary = {}
    for base in sorted(BASES):
        if base not in datasets:
            continue
        info = datasets[base]["methods"]["selected"]
        primary[base] = {
            "passes_protocol_vs_consensus2": all(info["vs_consensus2"][metric] for metric in
                ("within_2pp", "practical_saving", "token_reduction_supported")),
            "supported_reduction_vs_one_valid": info["vs_one_valid"]["token_reduction_supported"],
            "below_2pp_loss_bound_vs_one_valid": info["vs_one_valid"]["within_2pp"],
        }
    write_json(out / "replay_summary.json", {
        "selected": config["selected"], "policy_sha256": sha256_file(out / "frozen_policy.json"),
        "complete_planned_coverage": all(datasets.get(base, {}).get("n", 0) == 200 for base in BASES),
        "datasets": datasets, "primary": primary,
        "phase4_replay_note": "Legacy GRU/first-box uses Phase 4 canonical voting inside the bundled policy." if phase4_controls else None,
    })
    with (out / "replay_summary.csv").open("w", newline="", encoding="utf-8") as handle:
        columns = ("dataset", "method", "n", "accuracy", "mean_tokens", "stopped", "abstentions",
                   "delta_accuracy_pp", "token_ratio", "losses", "gains", "loss_upper_97_5", "within_2pp")
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for base, subset in datasets.items():
            for method, values in subset["methods"].items():
                writer.writerow(dict(dataset=base, method=method, n=subset["n"], **values, **values["vs_consensus2"]))
    print(f"Evaluated {len(predictions)} questions with {config['selected']}.", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("fit", "replay"))
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--historical", type=Path, default=ROOT / "results/phase4")
    parser.add_argument("--no-historical", action="store_true")
    parser.add_argument("--phase4-controls", action="store_true", help="Add old GRU and first-box replay controls")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.mode == "fit":
        fit(args.out.resolve(), None if args.no_historical else args.historical.resolve())
    else:
        replay(args.out.resolve(), args.phase4_controls)


if __name__ == "__main__":
    main()
