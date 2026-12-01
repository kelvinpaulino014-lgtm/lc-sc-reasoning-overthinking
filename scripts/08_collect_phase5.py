"""Collect two complete, reproducible lots of two per question without opening labels."""
import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import torch
import transformers

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import phase5_generation as generation

OUT = ROOT / "results/phase5"
PARTITION = {"dev": ("train", "calibration"), "holdout": ("holdout",)}
TRACE_FILE = {"dev": "dev_traces.jsonl", "holdout": "replay_traces.jsonl"}


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def sha(data):
    return hashlib.sha256(data).hexdigest()


@contextmanager
def writer_lock(path):
    with path.open("a+b") as lock:
        if lock.tell() == 0:
            lock.write(b"0")
            lock.flush()
        lock.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def load_inputs(out, partition):
    text = (out / "inputs.jsonl").read_bytes()
    manifest = json.loads((out / "split_manifest.json").read_text(encoding="utf-8"))
    if sha(text) != manifest["sha256"]["inputs.jsonl"]:
        raise ValueError("Input questions differ from the frozen split manifest")
    allowed = {"question_id", "dataset", "split", "question"}
    rows = [json.loads(line) for line in text.splitlines()]
    if not rows or any(set(row) != allowed or not all(isinstance(v, str) and v for v in row.values()) for row in rows):
        raise ValueError("Inputs must contain exactly the four nonempty blind fields")
    if len({r["question_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate question IDs in the frozen manifest")
    return [r for r in rows if r["split"] in PARTITION[partition]], sha(text)


def recover(path, rows):
    if not path.exists():
        return 0
    done = 0
    with path.open("r+b") as handle:
        while True:
            pos = handle.tell()
            line = handle.readline()
            if not line:
                return done
            if not line.endswith(b"\n"):
                handle.truncate(pos)
                handle.flush()
                os.fsync(handle.fileno())
                print("Recovered interrupted trailing record", flush=True)
                return done
            row = json.loads(line)
            if done >= len(rows) or any(row[k] != rows[done][k] for k in ("question_id", "dataset", "split")):
                raise ValueError(f"Record order or split differs at {done}")
            expected = [generation.batch_seed(rows[done], lot, 2) for lot in range(2)]
            if row["seeds"] != expected or len(row["traces"]) != 4 or row["schema"] != generation.SCHEMA:
                raise ValueError(f"Record seed, schema, or trace count differs at {done}")
            done += 1


def check_manifest(out, inputs_sha, deadline):
    gpu = torch.cuda.get_device_properties(0)
    protocol = {
        "schema": generation.SCHEMA, "model": generation.MODEL_ID, "revision": generation.REVISION,
        "dtype": "float16", "device": gpu.name, "inputs_sha256": inputs_sha,
        "generation": generation.GENERATION, "prompt": generation.PROMPT,
        "batch_layout": [2, 2],
        "seed_definition": "uint64 big-endian of SHA256('phase5-real-v1|dataset|question_id|batch_size|batch_idx')[:8]",
        "score_definition": "entropy in nats and sampled log probability after generation processors and warpers",
        "torch": str(torch.__version__), "cuda": torch.version.cuda,
        "transformers": transformers.__version__, "python": sys.version.split()[0],
        "generation_code_sha256": sha(Path(generation.__file__).read_bytes()),
    }
    path = out / "collection_manifest.json"
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8"))["protocol"] != protocol:
            raise ValueError("Existing collection has different input or generation protocol")
        return
    manifest = {
        "protocol": protocol, "created_utc": utc_now(), "platform": platform.platform(),
        "collector_code_sha256": sha(Path(__file__).read_bytes()), "deadline": deadline.isoformat(),
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
    }
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def collect_one(model, tokenizer, row, until):
    start = time.perf_counter()
    first = generation.generate_batch(model, tokenizer, row, 0, 2, until)
    if first is None:
        return None
    second = generation.generate_batch(model, tokenizer, row, 1, 2, until)
    if second is None:
        return None
    return {
        "schema": generation.SCHEMA, **{k: row[k] for k in ("question_id", "dataset", "split")},
        "seeds": [first["seed"], second["seed"]],
        "elapsed_sec": time.perf_counter() - start,
        "generation_sec": [b["elapsed_sec"] for b in (first, second)],
        "prompt_tokens": first["prompt_tokens"], "batch_steps": [b["batch_steps"] for b in (first, second)],
        "recorded_utc": utc_now(), "traces": first["traces"] + second["traces"],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--partition", choices=PARTITION, required=True)
    p.add_argument("--deadline", required=True, help="ISO-8601 timestamp with explicit timezone")
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--limit", type=int, help="Collect the given number of questions in this run")
    args = p.parse_args()
    deadline = datetime.fromisoformat(args.deadline)
    if deadline.tzinfo is None:
        p.error("Deadline requires a timezone")
    until = deadline.timestamp()
    if time.time() >= until:
        p.error("Deadline already reached")
    if args.limit is not None and args.limit < 1:
        p.error("--limit must be positive")
    rows, inputs_sha = load_inputs(args.out, args.partition)
    path = args.out / TRACE_FILE[args.partition]
    with writer_lock(args.out / "collection.lock"):
        if path.exists() and path.stat().st_size and not (args.out / "collection_manifest.json").exists():
            raise ValueError("Existing records without generation manifest")
        check_manifest(args.out, inputs_sha, deadline)
        done = recover(path, rows)
        if done == len(rows):
            print(f"Complete: {done} questions", flush=True)
            return
        target = min(done + args.limit, len(rows)) if args.limit is not None else len(rows)
        model, tokenizer = generation.load_model()
        with path.open("ab", buffering=0) as sink:
            for row in rows[done:target]:
                result = collect_one(model, tokenizer, row, until)
                if result is None:
                    break
                line = (json.dumps(result, separators=(",", ":"), ensure_ascii=False, allow_nan=False) + "\n").encode()
                if sink.write(line) != len(line):
                    raise OSError("Short record write")
                os.fsync(sink.fileno())
                done += 1
                lengths = [len(t["token_ids"]) for t in result["traces"]]
                print(f"{utc_now()} {done}/{len(rows)} {row['question_id']} "
                      f"tokens={lengths} elapsed={result['elapsed_sec']:.2f}s", flush=True)
    print(f"Saved {done}/{len(rows)} questions ({args.partition})", flush=True)


if __name__ == "__main__":
    main()
