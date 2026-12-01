"""Append blind integrity and resource checks for the Phase 5 experiment."""
import argparse
import hashlib
import json
import math
import subprocess
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "phase5"
IDENTITY = ("question_id", "dataset", "split")
CADENCE = 20 * 60


def records(path):
    if path.is_file():
        with path.open("rb") as handle:
            for line in handle:
                if line.endswith(b"\n"):
                    yield json.loads(line)


def question_key(row):
    return " ".join(row["question"].casefold().split())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit(out=OUT):
    errors = []
    counts = Counter()
    capped = Counter()
    plans = list(records(out / "inputs.jsonl"))
    registry = {}
    for row in plans:
        qid = row["question_id"]
        if qid in registry or set(row) - {*IDENTITY, "question", "source_id", "level", "subject", "stratum"}:
            errors.append(f"Duplicate or unexpected fields in generation input {qid}")
        registry[qid] = row
    historical = {question_key(row) for path in [*ROOT.glob("data/*_splits.jsonl"),
                  ROOT / "results/phase4/inputs.jsonl"] for row in records(path)}
    normalized = {question_key(row) for row in plans}
    if len(normalized) != len(plans) or historical & normalized:
        errors.append("Overlap within frozen inputs or with the project history.")
    checked = {}
    for artifact in ("inputs.jsonl", "labels.jsonl"):
        path = out / artifact
        if path.is_file():
            checked[artifact] = digest(path)
    for name in ("split_manifest.json", "manifest.json"):
        path = out / name
        if path.exists():
            hashes = json.loads(path.read_text(encoding="utf-8")).get("sha256", {})
            for artifact, checksum in checked.items():
                if artifact in hashes and hashes[artifact] != checksum:
                    errors.append(f"Manifest mismatch for {artifact}.")
    seen = set()
    duration = {}
    for name, valid_splits in [("dev_traces.jsonl", {"train", "calibration"}),
                               ("replay_traces.jsonl", {"holdout"})]:
        last = []
        for row in records(out / name):
            qid = row["question_id"]
            planned = registry.get(qid)
            if (planned is None or any(row[field] != planned[field] for field in IDENTITY)
                    or qid in seen or row["split"] not in valid_splits
                    or "answer_gold" in row or len(row["traces"]) != 4):
                errors.append(f"Invalid trace identity or schema in {name}: {qid}")
                continue
            seen.add(qid)
            partition = f'{row["dataset"]}/{row["split"]}'
            counts[partition] += 1
            last.append(row["elapsed_sec"])
            for trace in row["traces"]:
                tokens = trace["token_ids"]
                n = len(tokens)
                if (not 1 <= n <= 384 or len(trace["entropies"]) != n or len(trace["logprobs"]) != n
                        or not all(math.isfinite(x) and x >= -1e-5 for x in trace["entropies"])
                        or not all(math.isfinite(x) and x <= 1e-5 for x in trace["logprobs"])
                        or trace["eos"] != (tokens[-1] == 151645)
                        or (not trace["eos"] and n != 384)):
                    errors.append(f"Invalid token telemetry in {qid}.")
                capped[partition] += int(not trace["eos"])
        if last:
            duration[name] = round(sum(last[-12:]) / len(last[-12:]), 2)
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu,memory.used,utilization.gpu",
                          "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=8)
    return {"utc": datetime.now(timezone.utc).isoformat(), "expected": dict(
        Counter(f'{r["dataset"]}/{r["split"]}' for r in plans)), "completed": dict(counts),
        "capped_traces": dict(capped), "last_generation_mean_s": duration,
        "online_complete_rows": sum(1 for _ in records(out / "observations.jsonl")),
        "sha256": checked, "gpu_temperature_C_memory_MiB_util_pct": gpu.stdout.strip(),
        "errors": errors[:30], "error_count": len(errors)}


def record_audit(out=OUT):
    try:
        result = audit(out)
    except Exception as exc:
        result = {"utc": datetime.now(timezone.utc).isoformat(), "errors": [repr(exc)]}
    with (out / "audits.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(result, ensure_ascii=False) + "\n")
    print(json.dumps(result, ensure_ascii=False), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--start", required=True)
    p.add_argument("--deadline", required=True)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--once", action="store_true")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    start = datetime.fromisoformat(args.start).timestamp()
    deadline = datetime.fromisoformat(args.deadline).timestamp()
    now = time.time()
    next_audit = now if args.once else start + math.ceil((now - start) / CADENCE) * CADENCE
    while next_audit < deadline and not (args.out / "CLOSED.json").exists():
        delay = next_audit - time.time()
        if delay > 0:
            time.sleep(min(15, delay))
            continue
        record_audit(args.out)
        if args.once:
            return
        next_audit += CADENCE


if __name__ == "__main__":
    main()
