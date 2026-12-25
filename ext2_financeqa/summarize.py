"""Create per-question cost and paired comparison tables from saved runs only."""
import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parent
RUNS = ["train_base", "train_enhanced", "test_enhanced"]
TOOLS = ["search", "read", "annual", "metrics", "calculate"]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as fp:
        out = csv.DictWriter(fp, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def load(name, costs_only):
    batch = ROOT / "agent_workspace" / "outputs" / name
    scores = ROOT / "evaluation_outputs" / name
    judge, labels = {}, {}
    if not costs_only:
        report = read(scores / "score.json")
        meta = read(scores / "judge.json")
        if (not report["evaluation_complete"] or report["split"] != read(batch / "config.json")["split"] or
                meta["score_sha256"] != hashlib.sha256((scores / "score.json").read_bytes()).hexdigest() or
                meta["predictions_sha256"] != hashlib.sha256((batch / "predictions.json").read_bytes()).hexdigest() or
                meta["predictions_sha256"] != read(batch / "summary.json")["predictions_sha256"]):
            raise ValueError("Incomplete or mismatched score")
        labels = {r["question_id"]: r["context_quality"] for r in report["results"]}
        judge = {r["question_id"]: r for r in meta["requests"]}
    for pred in read(batch / "predictions.json"):
        qid = pred["question_id"]
        log = read(batch / "logs" / f"{qid}.json")
        traces = log["attempts"]
        calls = [c for t in traces for c in t["calls"]]
        counts = Counter(c["tool"] for c in calls)
        used = Counter()
        for t in traces:
            used.update(t.get("usage", {}))
        row = dict(run=name, question_id=qid, cik=log["task"]["company_cik"],
                   attempts=len(traces), seconds=round(sum(t["seconds"] for t in traces), 3),
                   input=used["inputTokens"], cached=used["cachedInputTokens"],
                   output=used["outputTokens"], total=used["totalTokens"],
                   uncached_input=used["inputTokens"] - used["cachedInputTokens"],
                   tools=len(calls), tool_ms=round(sum(c["ms"] for c in calls), 3),
                   **{k: counts[k] for k in TOOLS},
                   sequence=" > ".join(c["tool"] for c in calls),
                   cited=" ".join(map(str, traces[-1]["response"]["evidence"])))
        if not costs_only:
            row.update(label=labels[qid], judge_seconds=judge[qid]["seconds"],
                       judge_tokens=judge[qid]["usage"]["total_tokens"])
        yield row


def summarize(rows):
    times = sorted(x["seconds"] for x in rows)
    n = len(rows)
    return {"n": n, "mean_seconds": sum(times)/n, "median_seconds": statistics.median(times),
            "p95_seconds": times[math.ceil(n * 0.95) - 1],
            "mean_tokens": sum(x["total"] for x in rows) / n,
            "uncached_input": sum(x["uncached_input"] for x in rows),
            "mean_calls": sum(x["tools"] for x in rows) / n,
            "tool_seconds": sum(x["tool_ms"] for x in rows) / 1000,
            "call_distribution": dict(Counter(x["tools"] for x in rows)),
            "questions_using_tool": {k: sum(x[k] > 0 for x in rows) for k in TOOLS},
            "distinct_sequences": len({x["sequence"] for x in rows}),
            "labels": dict(Counter(x["label"] for x in rows if "label" in x))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--costs-only", action="store_true")
    args = parser.parse_args()
    target = ROOT / "analysis"
    target.mkdir(exist_ok=True)
    data = {run: list(load(run, args.costs_only)) for run in RUNS}
    summary = {run: summarize(rows) for run, rows in data.items()}
    if not args.costs_only:
        paired = []
        for a, b in zip(data["train_base"], data["train_enhanced"], strict=True):
            if a["question_id"] != b["question_id"]:
                raise ValueError("Cannot pair the two runs")
            paired.append(dict(question_id=a["question_id"], base=a["label"], enhanced=b["label"],
                               delta_tokens=b["total"]-a["total"],
                               delta_seconds=round(b["seconds"]-a["seconds"], 3)))
        save_csv(target / "paired.csv", paired)
        summary["paired"] = dict(Counter(x["base"] + " -> " + x["enhanced"] for x in paired))
        save_csv(target / "questions.csv", sum(data.values(), []))
        (target / "statistics.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
