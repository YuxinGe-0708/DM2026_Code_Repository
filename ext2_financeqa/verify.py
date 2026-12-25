"""Offline integrity audit. Run from anywhere with Python 3.11+ and SQLite FTS5.

No model, network, labels, or evaluation files are accessed. This checks local
consistency, not semantic entailment, model provenance, or billing.
"""
import argparse
from collections import Counter
from contextlib import closing
from datetime import datetime
from functools import cache
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import sys

ROOT = Path(__file__).resolve().parent / "agent_workspace"
OUT = ROOT / "outputs"
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT))
import agent
import filings


def check(condition, label):
    if not condition:
        raise ValueError(label)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check_method(method):
    variant = method["variant"]
    check(variant in ("base", "enhanced"), "unknown method")
    files = {"agent.py", "llm.py", "run.py", "facts.py", "filings.py",
             "prompts/system.txt", "artifacts/filings.sqlite"}
    if variant == "enhanced":
        files.add("prompts/lessons.txt")
    files.update(p.relative_to(ROOT).as_posix() for p in (ROOT / "data").rglob("*") if p.is_file())
    check(files == set(method["sha256"]), f"file list changed: {files ^ set(method['sha256'])}")
    for name in files:
        check(sha(ROOT / name) == method["sha256"][name], f"SHA-256 mismatch: {name}")
    for field, expected in dict(system=agent.system(variant), developer=agent.DEVELOPER,
                                tools=agent.TOOLS, response_schema=agent.SCHEMA,
                                calls=agent.MAX_CALLS).items():
        check(method[field] == expected, f"method mismatch: {field}")


@cache
def report(path):
    # Parse the original HTML again, independently of the saved SQLite index.
    parser = filings.ReportHTML()
    parser.feed(path.read_text(encoding="utf-8"))
    parser.close()
    return list(filings._passages(parser.blocks))


def source_check(db, cik, name, result, stats):
    if name in {"search", "read"}:
        for hit in result:
            path = filings.REPORTS / hit["file"]
            year, seq = map(int, hit["ref"].split(":"))
            check(path.parent == filings.REPORTS / cik and seq > 0 and
                  int(path.stem.split("-")[-1][:4]) == year, "wrong report")
            page, section, text, _ = report(path)[seq - 1]
            check((page, section, text.strip()) == (hit["page"], hit["section"], hit["text"]),
                  f"HTML mismatch: {hit['ref']}")
            stats["passages"] += 1
    elif name == "annual":
        for s in result["series"]:
            for end, value, fact_id, frame, idx in s["points"]:
                row = db.execute("""
                    SELECT cik, fact_category, fact_name, unit, end_date, fact_value,
                           NULLIF(frame, ''), accession_number, filed_date
                    FROM financial_facts WHERE id=? AND form_type='10-K' AND fiscal_period='FY'
                """, (fact_id,)).fetchone()
                check(row == (cik, s["namespace"], s["tag"], s["unit"], end, value,
                              frame, *result["filings_10K"][idx]), f"fact mismatch: {fact_id}")
                stats["facts"] += 1


def replay(db, task, log, method, stats, threads):
    cik = task["company_cik"]
    attempts = log["attempts"]
    check(1 <= len(attempts) <= method["attempts"], "attempt count")
    for i, trace in enumerate(attempts, 1):
        check(("error" in trace) == (i < len(attempts)), "retry history")
        check(trace["input"] == {**agent.company_info(cik), "question": task["question"]},
              "prompt input")
        if "thread_id" in trace or i == len(attempts):
            check(trace["isolated"] and trace["model"] == method["model"], "model settings")
            check(trace["thread_id"] not in threads, "thread reused")
            threads.add(trace["thread_id"])
        actual = []
        box = agent.Toolbox(cik, method["variant"] == "enhanced", actual)
        for call in trace["calls"]:
            # Dispatch only the built-in allowlisted tools. Never execute SQL from logs.
            box(call["tool"], call["args"], call["call_id"])
            original = call.copy()
            check(original.pop("ms") >= 0, "negative duration")
            actual[-1].pop("ms")
            check(original == actual[-1], f"replay mismatch at attempt {i}, call {call['number']}")
            if call["ok"]:
                stats["successful"] += 1
                source_check(db, cik, call["tool"], call["result"], stats)
    response = attempts[-1]["response"]
    check(response["answer"].strip() and response["answer"] == log["prediction"]["answer"],
          "answer differs from final response")
    cited = response["evidence"]
    check(all(type(n) is int and 1 <= n <= len(actual) and actual[n-1]["ok"] for n in cited),
          "invalid evidence reference")
    check(any(actual[n-1]["tool"] in ("annual", "search", "read") for n in cited),
          "no source cited")
    stats["references"] += len(cited)


def audit(dest, db, lock):
    config = read(dest / "config.json")
    method, split = config["method"], config["split"]
    check(split in ("train", "test"), "unknown split")
    check_method(method)
    start = read(dest / "start.json")["started"]
    if split == "test":
        frozen = read(ROOT / "artifacts" / lock)
        check(frozen["method"] == method and
              datetime.fromisoformat(frozen["frozen"]) <= datetime.fromisoformat(start),
              "method differs from pre-test freeze")
    questions = ROOT / split / "questions.json"
    predfile = dest / "predictions.json"
    check(config["questions_sha256"] == sha(questions), "question file changed")
    tasks, predictions = read(questions), read(predfile)
    ids = [q["question_id"] for q in tasks]
    check(len(ids) == len(set(ids)) and ids == [p["question_id"] for p in predictions],
          "duplicate, missing or reordered predictions")
    check(set(ids) == {p.stem for p in (dest / "logs").glob("*.json")}, "log list")
    traces, stats, threads = [], Counter(), set()
    for task, pred in zip(tasks, predictions):
        qid = task["question_id"]
        try:
            log = read(dest / "logs" / (qid + ".json"))
            check(task == log["task"] and pred == log["prediction"] and
                  set(pred) == {"question_id", "answer"}, "task or prediction mismatch")
            replay(db, task, log, method, stats, threads)
            traces.extend(log["attempts"])
        except Exception as exc:
            raise ValueError(f"{qid}: {exc}") from exc

    summary = read(dest / "summary.json")
    usage = Counter()
    for t in traces:
        usage.update(t.get("usage", {}))
    calls = [c for t in traces for c in t["calls"]]
    wall = (datetime.fromisoformat(summary["finished"]) - datetime.fromisoformat(start)).total_seconds()
    recomputed = dict(started=start, questions=len(tasks), attempts=len(traces), wall_seconds=wall,
                      question_seconds=round(sum(t["seconds"] for t in traces), 3),
                      usage=dict(usage), model_requests=sum(t.get("model_requests", 0) for t in traces),
                      tool_counts=dict(Counter(c["tool"] for c in calls if c["number"] <= method["calls"])),
                      tool_errors=sum(not c["ok"] for c in calls), predictions_sha256=sha(predfile))
    for field, value in recomputed.items():
        check(summary[field] == value, f"summary mismatch: {field}")
    print(f"PASS {dest.name} | questions={len(tasks)}, attempts={len(traces)}, "
          f"replayed={len(calls)}, errors={recomputed['tool_errors']}, "
          f"references={stats['references']}, passages={stats['passages']}, facts={stats['facts']}, "
          f"tokens={usage['totalTokens']}, question_s={recomputed['question_seconds']}, wall_s={wall}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batches", nargs="*", help="default: all batches with a summary")
    parser.add_argument("--lock", default="method.json", help="test freeze filename in artifacts")
    args = parser.parse_args()
    if not re.fullmatch(r"[\w-]+\.json", args.lock) or any(
            not re.fullmatch(r"[\w-]+", name) for name in args.batches):
        parser.error("supply filenames, not paths")
    names = args.batches or sorted(p.parent.name for p in OUT.glob("*/summary.json"))
    if not names:
        parser.error("no completed batches")
    with closing(sqlite3.connect((ROOT / "data/finance.db").as_uri() + "?mode=ro", uri=True)) as db:
        for name in names:
            try:
                audit(OUT / name, db, args.lock)
            except Exception as exc:
                parser.exit(1, f"FAIL {name}: {exc}\n")


if __name__ == "__main__":
    main()
