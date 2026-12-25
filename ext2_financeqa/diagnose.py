"""Paired retrieval-only diagnostic on the train set. Does not call a model."""
import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent
WORK = ROOT / "agent_workspace"
sys.path.insert(0, str(WORK))
import filings


def run():
    questions = json.loads((WORK / "train/questions.json").read_text(encoding="utf-8"))
    rows = []
    for i, q in enumerate(questions):
        row = {"id": q["question_id"], "is_market_risk": "market risk" in q["question"].lower()}
        for enhanced in (bool(i % 2), not bool(i % 2)):
            tic = time.perf_counter()
            hits = filings.search(q["company_cik"], q["question"], limit=5, enhanced=enhanced)
            row["enhanced" if enhanced else "base"] = dict(
                ms=round((time.perf_counter() - tic) * 1000, 3),
                sections=[h["section"] for h in hits], refs=[h["ref"] for h in hits],
                chars=sum(len(h["text"]) for h in hits))
        rows.append(row)
    summary = {}
    for v in ("base", "enhanced"):
        subset = [r[v]["sections"] for r in rows if r["is_market_risk"]]
        summary[v] = dict(n=len(rows), ms=sum(r[v]["ms"] for r in rows) / len(rows),
                          mean_chars=sum(r[v]["chars"] for r in rows) / len(rows),
                          risk_queries=len(subset), top1_7A=sum(s[:1] == ["Item 7A"] for s in subset),
                          top5_7A=sum(s.count("Item 7A") for s in subset))
    print(json.dumps(summary, indent=2))
    return {"summary": summary, "details": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "analysis" / "retrieval.json")
    output = parser.parse_args().output
    output.parent.mkdir(exist_ok=True)
    with output.open("x", encoding="utf-8") as f:
        json.dump(run(), f, ensure_ascii=False, indent=2)
