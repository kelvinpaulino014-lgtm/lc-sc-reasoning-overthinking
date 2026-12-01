"""Run the approved execution stages within the fixed local deadline."""
import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from importlib import import_module
from pathlib import Path

audit = import_module("11_audit_phase5")
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "phase5"


def event(stage, **details):
    payload = {"utc": datetime.now(timezone.utc).isoformat(), "stage": stage, **details}
    print(json.dumps(payload, ensure_ascii=False), flush=True)
    with (OUT / "execution.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False) + "\n")


def start(stage, script, *args):
    command = [sys.executable, "-u", "scripts/" + script, *map(str, args)]
    env = os.environ.copy()
    deps = str(OUT / "deps")
    env["PYTHONPATH"] = deps + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    with (OUT / (stage + ".log")).open("ab") as log:
        process = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, env=env)
    event(stage, process=process.pid, argv=command)
    return process


def wait(stage, process, until=None):
    timeout = max(1, until - time.time()) if until is not None else None
    try:
        status = process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        if os.name == "nt":
            subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"],
                           capture_output=True, timeout=10, check=False)
        else:
            process.kill()
        status = process.wait(timeout=10)
        event(stage, deadline_exceeded=True)
    event(stage, exit_code=status)
    return status


def timestamps(deadline, reserve):
    return datetime.fromtimestamp(deadline.timestamp() - reserve, tz=deadline.tzinfo).isoformat()


def make_allocation(deadline, dev):
    """Use runtime telemetry only, with a fixed safety buffer for analysis and warmup."""
    now = datetime.now(deadline.tzinfo)
    remaining = (deadline - now).total_seconds()
    baseline = statistics.mean(row["elapsed_sec"] for row in dev)
    replay_s = max(22.6, baseline) * 400
    benchmark_s = 80 * max(1.0, baseline / 22.6)
    n_online = next((n for n in (48, 36, 24)
                     if replay_s + benchmark_s * 2 * n + 900 <= remaining), 24)
    reserve = int(benchmark_s * 2 * n_online + 900)
    return {"created": now.isoformat(), "remaining_s": round(remaining), "dev_mean_s": baseline,
            "prior_online_s_per_question": 80, "forecast_online_s_per_question": benchmark_s,
            "forecast_full_replay_s": replay_s, "n_online_per_dataset": n_online,
            "holdout_deadline": timestamps(deadline, reserve), "online_deadline": timestamps(deadline, 420),
            "decision_inputs": "only development generation durations and elapsed time"}


def run(deadline):
    dev = list(audit.records(OUT / "dev_traces.jsonl"))
    if len(dev) != 160 or len({row["question_id"] for row in dev}) != 160:
        raise RuntimeError("Development collection is incomplete.")
    counts = Counter((r["dataset"], r["split"]) for r in dev)
    expected = {(ds, split): n for ds in ("gsm8k", "math") for split, n in (("train", 48), ("calibration", 32))}
    if dict(counts) != expected:
        raise RuntimeError("Development partition sizes do not match the manifest.")
    inspection = audit.audit()
    if inspection["errors"]:
        raise ValueError(inspection["errors"])
    allocation_file = OUT / "allocation.json"
    if allocation_file.exists():
        allocation = json.loads(allocation_file.read_text(encoding="utf-8"))
    else:
        allocation = make_allocation(deadline, dev)
        allocation_file.write_text(json.dumps(allocation, indent=2) + "\n", encoding="utf-8")
    event("allocation", **allocation)
    if (OUT / "frozen_policy.json").exists():
        sys.path.insert(0, str(ROOT))
        from src.phase5_policy import load_frozen
        load_frozen(OUT)
        training = None
        event("training_reused")
    else:
        training = start("training", "09_train_phase5.py", "fit", "--out", OUT)
    holdout_end = datetime.fromisoformat(allocation["holdout_deadline"]).timestamp() + 30
    already_collected = sum(1 for _ in audit.records(OUT / "replay_traces.jsonl"))
    replay_data = None
    if already_collected < 400 and time.time() < holdout_end - 30:
        replay_data = start("holdout_generation", "08_collect_phase5.py", "--partition", "holdout",
                            "--deadline", allocation["holdout_deadline"], "--out", OUT)
    else:
        event("holdout_generation_reused", complete_questions=already_collected)
    training_status = wait("training", training, holdout_end) if training is not None else 0
    holdout_status = wait("holdout_generation", replay_data, holdout_end) if replay_data is not None else 0
    if training_status or holdout_status:
        raise RuntimeError("A pipeline stage failed. See the stage logs.")
    inspection = audit.audit()
    if inspection["errors"]:
        raise ValueError(inspection["errors"])
    online = start("online", "10_benchmark_phase5_online.py", "--out", OUT,
                   "--n-per-dataset", allocation["n_online_per_dataset"],
                   "--deadline", allocation["online_deadline"])
    online_status = wait("online", online, datetime.fromisoformat(allocation["online_deadline"]).timestamp() + 30)
    replay = start("replay", "09_train_phase5.py", "replay", "--out", OUT, "--phase4-controls")
    replay_status = wait("replay", replay, deadline.timestamp() - 90)
    online_analysis_status = None
    if (OUT / "observations.jsonl").is_file() and (OUT / "observations.jsonl").stat().st_size:
        online_analysis_status = wait("online_analysis", start(
            "online_analysis", "11_analyze_phase5_online.py", "--out", OUT))
    event("stages_finished", replay_exit=replay_status, online_exit=online_status,
          online_analysis_exit=online_analysis_status)
    audit.record_audit()
    report_status = wait("report", start("report", "11_report_phase5.py"))
    status = {"final_utc": datetime.now(timezone.utc).isoformat(), "replay_exit": replay_status,
              "online_exit": online_status, "analysis_exit": online_analysis_status, "report_exit": report_status}
    (OUT / "CLOSED.json").write_text(json.dumps(status) + "\n", encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--deadline", required=True)
    p.add_argument("--await-development", action="store_true")
    args = p.parse_args()
    deadline = datetime.fromisoformat(args.deadline)
    if deadline.tzinfo is None or datetime.now(deadline.tzinfo) >= deadline:
        p.error("The deadline must be timezone-aware and in the future.")
    if os.name == "nt":
        from ctypes import windll
        # Keep the system available without altering its persistent power settings.
        windll.kernel32.SetThreadExecutionState(0x80000001)
    if args.await_development:
        event("waiting_for_development")
        while sum(1 for _ in audit.records(OUT / "dev_traces.jsonl")) < 160:
            if datetime.now(deadline.tzinfo) >= deadline:
                raise RuntimeError("Development did not finish within the window.")
            time.sleep(20)
        # The collector flushes the last row before releasing the GPU and file lock.
        time.sleep(8)
    run(deadline)


if __name__ == "__main__":
    main()
