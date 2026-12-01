"""Run paired, end-to-end GPU measurements for the frozen Phase 5 policy."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.phase5_generation import generate_batch, load_model
from src.phase5_policy import answers_for, decide, load_frozen, vote

METHODS = ("sc4_2x2", "sc4_4x1", "consensus2")
DATASETS = ("gsm8k", "math")
FEATURE_METHODS = {"confidence", "logistic", "mlp"}
MIB = 1024 ** 2


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def json_bytes(record: dict) -> bytes:
    return (json.dumps(record, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")


@contextmanager
def writer_lock(path: Path):
    """Keep a single local writer while permitting restart after process exit."""
    with path.open("a+b") as stream:
        stream.seek(0, 2)
        if stream.tell() == 0:
            stream.write(b"0")
            stream.flush()
        stream.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def load_blind_sample(path: Path, n_per_dataset: int) -> tuple[list[dict], dict, str]:
    raw = path.read_bytes()
    grouped = {dataset: [] for dataset in DATASETS}
    warmup = None
    seen = set()
    for line in raw.splitlines():
        row = json.loads(line)
        if set(row) != {"question_id", "dataset", "question", "split"}:
            raise ValueError("Generation accepts only the four blind input fields.")
        if row["question_id"] in seen or row["dataset"] not in grouped:
            raise ValueError(f"Duplicate ID or unsupported dataset: {row['question_id']}")
        seen.add(row["question_id"])
        if row["split"] == "holdout" and len(grouped[row["dataset"]]) < n_per_dataset:
            grouped[row["dataset"]].append(row)
        elif row["split"] == "train" and warmup is None:
            warmup = row
    if warmup is None or any(len(grouped[dataset]) != n_per_dataset for dataset in DATASETS):
        raise ValueError("Missing development warm-up or insufficient holdout questions.")
    ordered = [row for pair in zip(*(grouped[key] for key in DATASETS)) for row in pair]
    return ordered, warmup, sha_bytes(raw)


def method_plan(frozen: dict, include_one_valid: bool) -> tuple[list[str], str]:
    family = frozen["selected"]["method"]
    methods = list(METHODS)
    if family not in methods:
        methods.append("selected")
    if include_one_valid and family != "one_valid":
        methods.append("one_valid")
    return methods, family if family in METHODS else "selected"


def counterbalanced_order(methods: list[str], index: int, dataset: str) -> list[str]:
    # Rotate within each dataset and reverse in alternating blocks. Opposite
    # dataset offsets avoid repeating the same order on neighboring questions.
    size = len(methods)
    offset = index + (1 if dataset == DATASETS[1] else 0)
    order = methods[::-1] if (offset // size) % 2 else methods
    start = offset % size
    return order[start:] + order[:start]


def read_checkpoint(path: Path, questions: list[dict], methods: list[str]) -> int:
    if not path.exists():
        return 0
    completed = 0
    with path.open("r+b") as stream:
        while line := stream.readline():
            if not line.endswith(b"\n"):
                stream.seek(-len(line), os.SEEK_CUR)
                stream.truncate()
                stream.flush()
                os.fsync(stream.fileno())
                break
            row = json.loads(line)
            if completed >= len(questions):
                raise ValueError("Checkpoint has more questions than the frozen online sample.")
            for key in ("question_id", "dataset"):
                if row[key] != questions[completed][key]:
                    raise ValueError(f"Checkpoint question mismatch at row {completed}: {key}")
            if row["index_in_dataset"] != completed // len(DATASETS) or set(row["methods"]) != set(methods):
                raise ValueError(f"Checkpoint arms or index mismatch at row {completed}")
            completed += 1
    return completed


def freeze_run(path: Path, configuration: dict, checkpoint: Path) -> None:
    if path.exists():
        if json.loads(path.read_bytes())["configuration"] != configuration:
            raise ValueError("Online sample, code, or policy changed since the checkpoint.")
        return
    if checkpoint.exists() and checkpoint.stat().st_size > 0:
        raise ValueError("Online observations exist without a matching manifest.")
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as stream:
        stream.write(json_bytes({"created_utc": utc_now(), "configuration": configuration}))
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)


@torch.inference_mode()
def measure(row: dict, method: str, model, tokenizer, frozen: dict, deadline: float) -> dict | None:
    batch_sizes = (4,) if method == "sc4_4x1" else (2, 2)
    family = frozen["selected"]["method"] if method == "selected" else method
    traces = []
    batches = []
    decision_sec = 0.0
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    for batch_idx, batch_size in enumerate(batch_sizes):
        # Read scalar score telemetry only for decisions that need it on the
        # first batch; controls use the same decoder without this step.
        telemetry = batch_idx == 0 and family in FEATURE_METHODS
        batch = generate_batch(model, tokenizer, row, batch_idx, batch_size, deadline, telemetry=telemetry)
        if batch is None:
            return None
        traces.extend(batch["traces"])
        batches.append(batch)
        if batch_idx == 0 and len(batch_sizes) == 2 and method != "sc4_2x2":
            decision_start = time.perf_counter()
            should_continue = decide(method, traces, frozen)
            decision_sec = time.perf_counter() - decision_start
            if not should_continue:
                break

    answers = answers_for(traces)
    pred, confidence = vote(answers)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    lengths = [len(trace["token_ids"]) for trace in traces]
    return {
        "pred": pred,
        "confidence": confidence,
        "tokens": sum(lengths),
        "n_traces": len(traces),
        "batch_sizes": [len(batch["traces"]) for batch in batches],
        "seeds": [batch["seed"] for batch in batches],
        "batch_sha256": [
            sha_bytes(json_bytes({"token_ids": [trace["token_ids"] for trace in batch["traces"]]}))
            for batch in batches
        ],
        "batch_generation_sec": [batch["elapsed_sec"] for batch in batches],
        "elapsed_sec": elapsed,
        "controller_sec": decision_sec,
        "peak_allocated_mib": torch.cuda.max_memory_allocated() / MIB,
        "peak_reserved_mib": torch.cuda.max_memory_reserved() / MIB,
        "token_lengths": lengths,
        "eos": [trace["eos"] for trace in traces],
        "n_answered": sum(answer is not None for answer in answers),
        "trace_answers": answers,
    }


def assert_paired_batches(results: dict) -> None:
    reference = results["sc4_2x2"]
    for method, result in results.items():
        if method in {"sc4_4x1", "sc4_2x2"}:
            continue
        n = len(result["batch_sizes"])
        if (result["batch_sha256"] != reference["batch_sha256"][:n]
                or result["seeds"] != reference["seeds"][:n]
                or result["batch_sizes"] != reference["batch_sizes"][:n]):
            raise RuntimeError(f"Shared batches diverged for {method}. Online pairing would be invalid.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "phase5")
    ap.add_argument("--n-per-dataset", type=int, choices=(24, 36, 48), default=48)
    ap.add_argument("--deadline", required=True, help="Time-zone-aware ISO timestamp")
    ap.add_argument("--include-one-valid", action="store_true")
    args = ap.parse_args()
    end = datetime.fromisoformat(args.deadline)
    if end.utcoffset() is None:
        ap.error("--deadline must include its time zone")
    deadline = end.timestamp()
    if time.time() >= deadline:
        ap.error("--deadline has already passed")
    out = args.out.resolve()
    frozen = load_frozen(out)
    methods, selected_alias = method_plan(frozen, args.include_one_valid)
    questions, warmup, input_digest = load_blind_sample(out / "inputs.jsonl", args.n_per_dataset)
    if not torch.cuda.is_available():
        raise RuntimeError("The online benchmark requires a CUDA GPU.")
    configuration = {
        "schema": "phase5-online-v1",
        "input_sha256": input_digest,
        "collection_manifest_sha256": sha_bytes((out / "collection_manifest.json").read_bytes()),
        "script_sha256": sha_bytes(Path(__file__).read_bytes()),
        "generation_module_sha256": sha_bytes((ROOT / "src" / "phase5_generation.py").read_bytes()),
        "decision_module_sha256": sha_bytes((ROOT / "src" / "phase5_policy.py").read_bytes()),
        "policy_sha256": sha_bytes(json_bytes(frozen)),
        "selected_method": frozen["selected"]["method"],
        "selected_alias": selected_alias,
        "methods": methods,
        "n_per_dataset": args.n_per_dataset,
        "ordered_question_ids": [row["question_id"] for row in questions],
        "warmup_question_id": warmup["question_id"],
        "gpu": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "latency_scope": "CUDA-synchronized wall clock from prompt preparation through final vote",
        "telemetry_scope": "Only first-batch scores required by a decision are calculated during online timing",
        "batch_digest": "SHA-256 of a UTF-8 JSON object with the retained token ID sequence for each continuation",
    }
    checkpoint = out / "observations.jsonl"
    with writer_lock(out / "online.lock"):
        freeze_run(out / "online_manifest.json", configuration, checkpoint)
        completed = read_checkpoint(checkpoint, questions, methods)
        if completed == len(questions):
            print(f"Complete already: {completed} online questions.", flush=True)
            return
        model, tokenizer = load_model()
        warmup_results = {}
        for method in methods:
            result = measure(warmup, method, model, tokenizer, frozen, deadline)
            if result is None:
                print("Deadline reached during warm-up.", flush=True)
                return
            warmup_results[method] = result
        assert_paired_batches(warmup_results)
        with checkpoint.open("ab", buffering=0) as stream:
            for i, row in enumerate(questions[completed:], start=completed):
                if time.time() >= deadline:
                    break
                index = i // len(DATASETS)
                order = counterbalanced_order(methods, index, row["dataset"])
                measurements = {}
                for method in order:
                    result = measure(row, method, model, tokenizer, frozen, deadline)
                    if result is None:
                        break
                    measurements[method] = result
                if len(measurements) != len(methods):
                    break
                assert_paired_batches(measurements)
                record = {
                    "question_id": row["question_id"],
                    "dataset": row["dataset"],
                    "split": row["split"],
                    "index_in_dataset": index,
                    "utc": utc_now(),
                    "order": order,
                    "methods": measurements,
                }
                line = json_bytes(record)
                if stream.write(line) != len(line):
                    raise OSError("Incomplete online checkpoint write.")
                os.fsync(stream.fileno())
                completed = i + 1
                print(f"{utc_now()} {completed}/{len(questions)} {row['question_id']} "
                      f"seconds={sum(m['elapsed_sec'] for m in measurements.values()):.2f}", flush=True)
        print(f"Saved {completed}/{len(questions)} fully paired online questions.", flush=True)


if __name__ == "__main__":
    main()
