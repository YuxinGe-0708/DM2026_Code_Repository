"""Build the index, freeze the method, then run a split in isolated model calls."""
import argparse
import concurrent.futures as futures
from collections import Counter
import datetime as dt
import hashlib
import json
from pathlib import Path
import platform
import re
import sqlite3
import subprocess
import time

import agent
import filings
import llm

ROOT = agent.ROOT
DEFAULT_MODEL = "gpt-6-luna"


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="milliseconds")


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def snapshot(variant, model, workers):
    files = [ROOT / f for f in ("agent.py", "llm.py", "run.py", "facts.py", "filings.py",
                                 "prompts/system.txt", "artifacts/filings.sqlite")]
    if variant == "enhanced":
        files.append(ROOT / "prompts/lessons.txt")
    files += sorted(p for p in (ROOT / "data").rglob("*") if p.is_file())
    return dict(model=model, effort="low", variant=variant, workers=workers,
                calls=agent.MAX_CALLS, timeout_s=150, attempts=2, system=agent.system(variant),
                developer=agent.DEVELOPER, tools=agent.TOOLS, response_schema=agent.SCHEMA,
                python=platform.python_version(), sqlite=sqlite3.sqlite_version,
                os=platform.platform(), codex=subprocess.check_output(
                    [llm.codex_binary(), "--version"], encoding="utf-8").strip(),
                sha256={p.relative_to(ROOT).as_posix(): digest(p) for p in files})


def solve(task, config, dest):
    qid = task["question_id"]
    logfile = dest / "logs" / (qid + ".json")
    record = read(logfile) if logfile.exists() else dict(task=task, attempts=[])
    if record["task"] != task:
        raise ValueError("Task changed")
    if "prediction" in record:
        return record
    for i in range(len(record["attempts"]), config["attempts"]):
        start = time.perf_counter()
        trace = {"started": now()}
        record["attempts"].append(trace)
        try:
            record["prediction"] = agent.answer(task, config, trace)
        except Exception as exc:
            trace["error"] = f"{type(exc).__name__}: {exc}"
            print(qid, "attempt", i + 1, trace["error"][:240], flush=True)
        trace.update(finished=now(), seconds=round(time.perf_counter() - start, 3))
        write(logfile, record)
        if "prediction" in record:
            break
        time.sleep(2)
    if "prediction" not in record:
        raise RuntimeError(f"Failed task {qid}. See {logfile}")
    return record


def run(split, dest, config, resume):
    questions = ROOT / split / "questions.json"
    tasks = read(questions)
    ids = [q["question_id"] for q in tasks]
    if len(set(ids)) != len(ids) or any(not re.fullmatch(r"[A-Za-z0-9_-]+", q) for q in ids):
        raise ValueError("Invalid or duplicate question IDs")
    run_config = dict(split=split, questions_sha256=digest(questions), method=config)
    if resume:
        if read(dest / "config.json") != run_config or (dest / "predictions.json").exists():
            raise RuntimeError("Resume is only for an incomplete, identical run")
    else:
        dest.mkdir(exist_ok=False, parents=True)
        write(dest / "config.json", run_config)
        write(dest / "start.json", {"started": now()})
    records = {}
    with futures.ThreadPoolExecutor(max_workers=config["workers"]) as pool:
        jobs = [pool.submit(solve, task, config, dest) for task in tasks]
        for job in futures.as_completed(jobs):
            rec = job.result()
            qid = rec["task"]["question_id"]
            records[qid] = rec
            print(f"{len(records):2}/{len(tasks)} {qid}", flush=True)
    if snapshot(config["variant"], config["model"], config["workers"]) != config:
        raise RuntimeError("Method changed during run")
    ordered = [records[q] for q in ids]
    traces = [t for r in ordered for t in r["attempts"]]
    calls = [x for t in traces for x in t.get("calls", [])]
    usage = Counter()
    for t in traces:
        usage.update(t.get("usage", {}))
    started, finished = read(dest / "start.json")["started"], now()
    write(dest / "predictions.json", [r["prediction"] for r in ordered])
    write(dest / "summary.json", dict(
        started=started, finished=finished, questions=len(tasks), attempts=len(traces),
        wall_seconds=(dt.datetime.fromisoformat(finished) - dt.datetime.fromisoformat(started)).total_seconds(),
        question_seconds=round(sum(t["seconds"] for t in traces), 3),
        usage=dict(usage), model_requests=sum(t.get("model_requests", 0) for t in traces),
        tool_counts=dict(Counter(x["tool"] for x in calls if x["number"] <= agent.MAX_CALLS)),
        tool_errors=sum(not x["ok"] for x in calls),
        predictions_sha256=digest(dest / "predictions.json")))
    print(json.dumps(read(dest / "summary.json"), indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "train", "freeze", "test"])
    parser.add_argument("--variant", choices=["base", "enhanced"], default="enhanced")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=5)
    parser.add_argument("--name", help="New output directory name inside outputs")
    parser.add_argument("--lock", default="method.json", help="Freeze file inside artifacts")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.action == "prepare":
        stats = filings.prepare()
        stats.update(finished=now(), sha256=digest(filings.INDEX))
        write(ROOT / "artifacts/preparation.json", stats)
        print(json.dumps(stats, indent=2))
        return
    if not re.fullmatch(r"[\w-]+\.json", args.lock):
        parser.error("Use a lock filename, not a path")
    lock = ROOT / "artifacts" / args.lock
    config = snapshot(args.variant, args.model, args.workers)
    if args.action == "freeze":
        if lock.exists():
            parser.error("Freeze file already exists. Use a new --lock name")
        write(lock, dict(frozen=now(), method=config))
        print("Frozen:", digest(lock))
        return
    if args.action == "test" and read(lock)["method"] != config:
        parser.error("Configuration differs from the frozen method")
    name = args.name or f"{args.action}_{args.variant}"
    if not re.fullmatch(r"[\w-]+", name):
        parser.error("Use an output name, not a path")
    run(args.action, ROOT / "outputs" / name, config, args.resume)


if __name__ == "__main__":
    main()
