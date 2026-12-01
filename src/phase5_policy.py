"""Between-batch decision and frozen CPU inference for Phase 5."""

from __future__ import annotations

import json
from fractions import Fraction
from pathlib import Path
from typing import Sequence

import numpy as np
from scipy.special import expit

from src.models.real_trace_policy import complete_answer, sha256_file
from src.models.real_trace_policy import vote as plurality_vote
from src.utils.answer_extractor import is_equivalent


MAX_TOKENS = 384
WINDOW = 24
POLICY_SCHEMA = "phase5-policy-v1"
FEATURE_NAMES = (
    "valid_fraction", "agreement", "vote_share", "vote_margin",
    "entropy_mean", "entropy_gap", "entropy_tail_mean", "entropy_tail_gap",
    "logprob_mean", "logprob_gap", "logprob_tail_mean", "logprob_tail_gap",
    "entropy_shift_mean", "entropy_shift_gap", "logprob_shift_mean", "logprob_shift_gap",
    "length_mean", "length_max", "length_gap", "eos_fraction", "any_cap",
    "answer_length_mean", "answer_length_gap", "best_logprob_has_answer",
)
FEATURE_GROUPS = {
    "no_vote": (0, 1, 2, 3, 21, 22, 23),
    "no_scores": (*range(4, 16), 23),
    "no_length": tuple(range(16, 21)),
}


def answers_for(traces: Sequence[dict]) -> list[str | None]:
    return [complete_answer(trace["text"]) for trace in traces]


def vote_key(answer: str | None) -> str | None:
    """Make decimal and fractional representations of the same rational vote together."""
    if answer is None:
        return None
    if len(answer) <= 128:
        try:
            return str(Fraction(answer))
        except (ValueError, ZeroDivisionError, OverflowError):
            pass
    return answer


def vote(answers: Sequence[str | None]) -> tuple[str | None, float]:
    return plurality_vote([vote_key(answer) for answer in answers])


def score(pred: str | None, gold: str) -> bool:
    """The Phase 4 mathematical evaluator, shared by all Phase 5 arms."""
    return is_equivalent(pred, gold)


def first_state(answers: Sequence[str | None]) -> str:
    keys = [vote_key(answer) for answer in answers]
    if None in keys:
        return "none" if keys.count(None) == 2 else "one"
    return "agree" if keys[0] == keys[1] else "disagree"


def _mean_gap(values) -> tuple[float, float]:
    first, second = map(float, values)
    return (first + second) / 2, abs(first - second)


def features(first_two: Sequence[dict], answers: Sequence[str | None] | None = None) -> np.ndarray:
    """Compute telemetry exclusively from the two continuations already observed."""
    if len(first_two) != 2:
        raise ValueError("Phase 5 requires exactly two first-batch traces")
    if answers is None:
        answers = answers_for(first_two)
    if len(answers) != 2:
        raise ValueError("Expected exactly two first-batch answers")

    state = first_state(answers)
    _, share = vote(answers)
    lengths = np.array([len(trace["token_ids"]) for trace in first_two], dtype=float)
    entropies = [np.asarray(trace["entropies"], dtype=float) for trace in first_two]
    logprobs = [np.asarray(trace["logprobs"], dtype=float) for trace in first_two]
    for length, entropy, logprob in zip(lengths, entropies, logprobs):
        if not 1 <= length <= MAX_TOKENS or len(entropy) != length or len(logprob) != length:
            raise ValueError("Invalid token-aligned telemetry")
        if not np.all(np.isfinite(entropy)) or not np.all(np.isfinite(logprob)):
            raise ValueError("Nonfinite token-aligned telemetry")
    entropy_all = np.array([row.mean() for row in entropies])
    entropy_last = np.array([row[-WINDOW:].mean() for row in entropies])
    logprob_all = np.array([row.mean() for row in logprobs])
    logprob_last = np.array([row[-WINDOW:].mean() for row in logprobs])
    eos = np.array([bool(trace["eos"]) for trace in first_two])
    answer_lengths = [min(len(answer or ""), 100) / 100 for answer in answers]
    values = (
        sum(answer is not None for answer in answers) / 2,
        float(state == "agree"), share, share if state != "disagree" else 0.0,
        *_mean_gap(entropy_all), *_mean_gap(entropy_last),
        *_mean_gap(logprob_all), *_mean_gap(logprob_last),
        *_mean_gap(entropy_last - entropy_all), *_mean_gap(logprob_last - logprob_all),
        float(lengths.mean() / MAX_TOKENS), float(lengths.max() / MAX_TOKENS),
        _mean_gap(lengths / MAX_TOKENS)[1], float(eos.mean()),
        float(np.any((~eos) & (lengths == MAX_TOKENS))),
        *_mean_gap(answer_lengths),
        float(answers[logprob_last.argmax()] is not None),
    )
    return np.array(values, dtype=float)


def predict(model: dict, values: np.ndarray) -> np.ndarray:
    """Evaluate the exported estimator without pickling or device transfers."""
    columns = model["columns"]
    scaled = (np.atleast_2d(values)[:, columns] - model["mean"]) / model["scale"]
    if model.get("shared"):
        x = scaled
        weights = model["shared"]["weights"]
        for i, (weight, bias) in enumerate(zip(weights, model["shared"]["biases"])):
            x = x @ np.asarray(weight) + bias
            if i < len(weights) - 1:
                x = np.maximum(x, 0)
        probabilities = expit(x)
        for index, constant in enumerate(model["shared"]["constants"]):
            if constant is not None:
                probabilities[:, index] = constant
        return probabilities
    outputs = []
    for head in model["heads"]:
        if "constant" in head:
            outputs.append(np.full(len(scaled), head["constant"]))
            continue
        x = scaled
        for i, (weights, bias) in enumerate(zip(head["weights"], head["biases"])):
            x = x @ np.asarray(weights) + bias
            if i < len(head["weights"]) - 1:
                x = np.maximum(x, 0)
        outputs.append(expit(x[:, 0]))
    return np.column_stack(outputs)


def continue_from(method: str, state: str, valid_logprob: float | None = None,
                  benefit: float | None = None, harm: float | None = None,
                  threshold: float | None = None, net_risk: bool = False) -> bool:
    if method == "sc4_2x2":
        return True
    if method == "sc2":
        return False
    if state == "none":
        return True
    if method == "consensus2":
        return state != "agree"
    if method == "one_valid":
        return state == "disagree"
    if method == "confidence":
        return state != "agree" and valid_logprob < threshold
    if method in {"logistic", "mlp"}:
        risk = benefit - harm if net_risk else benefit
        return risk > threshold
    raise ValueError(f"Unknown policy: {method}")


def candidate_confidence(first_two: Sequence[dict], answers: Sequence[str | None]) -> float:
    return max((float(np.mean(trace["logprobs"][-WINDOW:]))
                for trace, answer in zip(first_two, answers) if answer is not None), default=-np.inf)


def decide(method: str, first_two_traces: Sequence[dict], policy: dict | None = None) -> bool:
    """Return True to generate the second batch. No evaluator inputs are accepted."""
    if len(first_two_traces) != 2:
        raise ValueError("Expected exactly two traces for a batch decision")
    if method == "sc4_2x2":
        return True
    if method == "selected":
        if not policy:
            raise ValueError("A frozen policy is required")
        spec = policy["selected"]
        method = spec["method"]
    else:
        spec = {"method": method}
        if method in {"logistic", "mlp", "confidence"}:
            spec = policy["frozen_methods"][method]

    answers = answers_for(first_two_traces)
    state = first_state(answers)
    if state == "none" and method != "sc2":
        return True
    if method == "confidence":
        return continue_from(method, state, valid_logprob=candidate_confidence(first_two_traces, answers),
                             threshold=spec["threshold"])
    if method in {"logistic", "mlp"}:
        benefit, harm = predict(policy["models"][spec["model"]], features(first_two_traces, answers))[0]
        return continue_from(method, state, benefit=benefit, harm=harm, threshold=spec["threshold"])
    return continue_from(method, state)


def load_frozen(output_dir: Path) -> dict:
    path = Path(output_dir) / "frozen_policy.json"
    expected = path.with_suffix(".sha256").read_text(encoding="utf-8").strip()
    if sha256_file(path) != expected:
        raise ValueError("Frozen policy SHA256 mismatch")
    config = json.loads(path.read_text(encoding="utf-8"))
    if config["schema"] != POLICY_SCHEMA or tuple(config["features"]) != FEATURE_NAMES:
        raise ValueError("Frozen policy is incompatible with these features")
    if config["feature_sha256"] != sha256_file(Path(__file__)):
        raise ValueError("The policy implementation changed after freezing")
    return config
