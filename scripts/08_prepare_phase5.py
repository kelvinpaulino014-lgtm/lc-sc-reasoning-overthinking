"""Prepare a blinded and reproducible split for Phase 5."""
import hashlib
import json
import random
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.utils.answer_extractor import extract_last_boxed

OUT = ROOT / "results/phase5"
SEED = 30112026
GSM_REV = "740312add88f781978c0658806c59bc2815b9866"
MATH_REV = "21a5633873b6a120296cce3e2df9d5550074f4a3"
MATH500_REV = "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be"
SIZES = {"train": 48, "calibration": 32, "holdout": 200}


def records(path):
    with path.open(encoding="utf-8") as source:
        for line in source:
            yield json.loads(line)


def question_key(question):
    """Match exact questions despite spacing, letter case, or Unicode differences."""
    return "".join(unicodedata.normalize("NFKC", question).casefold().split())


def gsm_rows(snapshot, split):
    frame = pd.read_parquet(snapshot / f"main/{split}-00000-of-00001.parquet")
    for idx, row in enumerate(frame.itertuples(index=False)):
        solution, answer = row.answer.rsplit("####", 1)
        level = min(5, max(1, len(solution.strip().splitlines()) - 1))
        yield {
            "question_id": f"gsm8k_{split}_{idx:04d}", "dataset": "gsm8k",
            "question": row.question.strip(), "answer_gold": answer.strip().replace(",", ""),
            "subject": "arithmetic", "level": level, "stratum": str(level),
        }


def math_rows(snapshot, split, rejected):
    for file in sorted(snapshot.glob(f"*/{split}-00000-of-00001.parquet")):
        subject = file.parent.name
        frame = pd.read_parquet(file)
        for idx, row in enumerate(frame.itertuples(index=False)):
            answer = extract_last_boxed(row.solution, require_closed=True)
            if not answer:
                rejected["math_missing_reference_box"] += 1
                continue
            match = re.search(r"\d+", str(row.level))
            level = int(match.group()) if match else None
            yield {
                "question_id": f"math_{split}_{subject}_{idx:04d}", "dataset": "math",
                "question": row.problem.strip(), "answer_gold": answer,
                "subject": subject, "level": level, "stratum": f"{subject}:{level}",
            }


def fresh(rows, seen, rejected):
    selected = []
    for row in rows:
        key = question_key(row["question"])
        if key in seen:
            rejected[f"{row['dataset']}_question_overlap"] += 1
        else:
            selected.append(row)
            seen.add(key)
    return selected


def draw(pool, size, seed):
    """Draw proportionally by stratum and balance the order of any sample prefix."""
    if len(pool) < size:
        raise ValueError(f"Only {len(pool)} eligible questions for a requested sample of {size}")
    rng = random.Random(seed)
    strata = defaultdict(list)
    for row in pool:
        strata[row["stratum"]].append(row)
    weights = {s: len(group) * size / len(pool) for s, group in strata.items()}
    counts = {s: int(weight) for s, weight in weights.items()}
    remainder = size - sum(counts.values())
    for s in sorted(weights, key=lambda s: (counts[s] - weights[s], s))[:remainder]:
        counts[s] += 1
    scored = []
    for s, group in sorted(strata.items()):
        chosen = rng.sample(group, counts[s])
        for j, row in enumerate(chosen):
            scored.append(((j + rng.random()) / len(chosen), row))
    selected = [row for _, row in sorted(scored, key=lambda item: item[0])]
    selected_ids = {row["question_id"] for row in selected}
    return selected, [row for row in pool if row["question_id"] not in selected_ids]


def write_once(name, data):
    path = OUT / name
    encoded = data.encode("utf-8")
    if path.exists():
        if path.read_bytes() != encoded:
            raise ValueError(f"Different frozen data already exist at {path}")
    else:
        temp = path.with_suffix(".tmp")
        temp.write_bytes(encoded)
        temp.replace(path)
    return hashlib.sha256(encoded).hexdigest()


def get_snapshot(repo, revision, files, local_only=False):
    return Path(snapshot_download(repo, repo_type="dataset", revision=revision,
                                  allow_patterns=files, local_files_only=local_only,
                                  max_workers=7))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    gsm = get_snapshot("openai/gsm8k", GSM_REV, ["main/*.parquet"], local_only=True)
    math500 = get_snapshot("HuggingFaceH4/math-500", MATH500_REV, ["test.jsonl"], local_only=True)
    maths = get_snapshot("EleutherAI/hendrycks_math", MATH_REV, ["*/*.parquet"])
    math_files = sorted(maths.glob("*/*.parquet"))
    if len(math_files) != 14:
        raise ValueError(f"Expected 14 MATH Parquets and found {len(math_files)}")
    historical = sorted((ROOT / "data").glob("*_splits.jsonl"))
    historical.append(ROOT / "results/phase4/inputs.jsonl")
    excluded = {question_key(row["question"]) for file in historical for row in records(file)}
    math500_rows = list(records(math500 / "test.jsonl"))
    if len(math500_rows) != 500:
        raise ValueError("MATH-500 exclusion set must have 500 rows")
    excluded.update(question_key(row["problem"]) for row in math500_rows)
    seen = excluded.copy()
    rejected = Counter()
    test_sets = {
        "gsm8k": fresh(gsm_rows(gsm, "test"), seen, rejected),
        "math": fresh(math_rows(maths, "test", rejected), seen, rejected),
    }
    train_sets = {
        "gsm8k": fresh(gsm_rows(gsm, "train"), seen, rejected),
        "math": fresh(math_rows(maths, "train", rejected), seen, rejected),
    }
    assigned = {}
    for ds, pool in train_sets.items():
        train, remainder = draw(pool, SIZES["train"], SEED)
        calibration, _ = draw(remainder, SIZES["calibration"], SEED + 1)
        holdout, _ = draw(test_sets[ds], SIZES["holdout"], SEED + 2)
        assigned[ds] = {"train": train, "calibration": calibration, "holdout": holdout}
    inputs, labels = [], []
    # Alternate datasets inside each partition to keep a deadline-limited prefix balanced.
    for split in SIZES:
        for pair in zip(assigned["gsm8k"][split], assigned["math"][split]):
            for row in pair:
                common = {k: row[k] for k in ("question_id", "dataset")}
                common["split"] = split
                inputs.append({**common, "question": row["question"]})
                labels.append({**common, **{k: row[k] for k in ("answer_gold", "subject", "level", "stratum")}})
    keys = {question_key(row["question"]) for row in inputs}
    if len(keys) != len(inputs) or keys & excluded:
        raise ValueError("Split disjointness check failed")
    hashes = {}
    for name, rows in (("inputs.jsonl", inputs), ("labels.jsonl", labels)):
        hashes[name] = write_once(name, "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    snapshot_files = {"gsm8k": sorted(gsm.glob("main/*.parquet")), "math": math_files,
                      "math500": [math500 / "test.jsonl"]}
    source_hashes = {
        f"{source}/{file.parent.name}/{file.name}": hashlib.sha256(file.read_bytes()).hexdigest()
        for source, files in snapshot_files.items() for file in files
    }
    manifest = {
        "seed": SEED, "sha256": hashes, "per_dataset": SIZES, "datasets": list(assigned),
        "source_revisions": {"openai/gsm8k": GSM_REV, "EleutherAI/hendrycks_math": MATH_REV,
                             "HuggingFaceH4/math-500": MATH500_REV},
        "source_file_sha256": source_hashes,
        "historical_file_sha256": {file.relative_to(ROOT).as_posix(): hashlib.sha256(file.read_bytes()).hexdigest()
                                   for file in historical},
        "eligible_pools": {"train": {k: len(v) for k, v in train_sets.items()},
                           "holdout": {k: len(v) for k, v in test_sets.items()}},
        "historical_or_math500_distinct": len(excluded), "math500_exclusion_rows": len(math500_rows),
        "rejected": dict(rejected), "normalization": "NFKC, casefold, remove all whitespace",
        "math_source_ids": "published Parquet row order within split and subject at fixed revision",
        "math_reference": "last complete boxed expression from published gold solution",
    }
    write_once("split_manifest.json", json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"questions": len(inputs), **manifest}, ensure_ascii=False))


if __name__ == "__main__":
    main()
