"""The model selects each action. This module only defines and executes allowed tools."""
import json
import time
from pathlib import Path

import facts
import filings
import llm

ROOT = Path(__file__).resolve().parent
MAX_CALLS = 7
DEVELOPER = "Use only the provided finance tools. Your answer must be based on their results."
STRING = {"type": "string"}
INTEGER = {"type": "integer"}
STRINGS = {"type": "array", "items": STRING}


def obj(properties, required):
    return dict(type="object", properties=properties, required=required, additionalProperties=False)


def tool(name, description, required, **kwargs):
    return dict(type="function", name=name, description=description,
                inputSchema=obj(kwargs, [required]), deferLoading=False)


TOOLS = [
    tool("search", "Search 10-K text and tables by short English keyword query. "
         "Optional year is the report END year (default latest). limit 1..8, default 5.",
         "query", query=STRING, year=INTEGER, limit=INTEGER),
    tool("read", "Read a search ref and nearby blocks in report order. radius 0..5, default 2.",
         "ref", ref=STRING, radius=INTEGER),
    tool("metrics", "Discover database XBRL tags by English keywords. Default limit 15.",
         "query", query=STRING, limit=INTEGER),
    tool("annual", "Query annual SQLite facts by 1..12 XBRL names or aliases. "
         "years = latest N fiscal years (1..10, default 3). Available aliases include: "
         "revenue (verify definition), gross_profit, operating_income, net_income (parent), "
         "profit_loss (incl. NCI), pretax, tax, eps, opex, costs, rd, sales_marketing, ga, sbc, "
         "assets, cash, current_assets, current_liabilities, liabilities, equity, deferred_current, "
         "deferred_noncurrent, debt_current, debt_noncurrent, interest, cfo, cfi, cff, capex, "
         "dividends, buybacks.", "names", names=STRINGS, years=INTEGER),
    tool("calculate", "Evaluate 1..20 numeric expressions using + - * / and parentheses.",
         "expressions", expressions=STRINGS)
]
SCHEMA = obj({"answer": STRING, "evidence": {"type": "array", "items": INTEGER}},
             ["answer", "evidence"])


def system(variant):
    base = (ROOT / "prompts/system.txt").read_text(encoding="utf-8")
    if variant == "enhanced":
        base += "\n" + (ROOT / "prompts/lessons.txt").read_text(encoding="utf-8")
    return base


def company_info(cik):
    companies = json.loads((ROOT / "data/companies.json").read_text(encoding="utf-8"))
    name = next(x["name"] for x in companies if x["cik"] == cik)
    ends = sorted(p.stem.split("-")[-1] for p in (ROOT / "data/filings" / cik).glob("*.htm"))
    return {"company": name, "cik": cik, "available_10K_period_ends_YYYYMMDD": ends}


class Toolbox:
    def __init__(self, cik, enhanced, calls):
        self.cik, self.enhanced, self.calls = cik, enhanced, calls

    def execute(self, name, args):
        spec = next((t for t in TOOLS if t["name"] == name), None)
        if not spec or not isinstance(args, dict) or args.keys() - spec["inputSchema"]["properties"].keys():
            raise ValueError("Unknown tool or argument. Company scope is fixed.")
        if name == "search":
            return filings.search(self.cik, enhanced=self.enhanced, **args)
        if name == "read":
            return filings.read(self.cik, **args)
        if name == "calculate":
            return facts.calculate(**args)
        return {"metrics": facts.metrics, "annual": facts.annual}[name](self.cik, **args)

    def __call__(self, name, args, call_id):
        start = time.perf_counter()
        n = len(self.calls) + 1
        if n > MAX_CALLS + 2:
            raise RuntimeError("Repeated requests after budget exhaustion")
        entry = dict(number=n, tool=name, args=args, call_id=call_id)
        reply = dict(call=n, remaining=max(0, MAX_CALLS - n))
        try:
            if n > MAX_CALLS:
                raise ValueError("No calls left. Answer with the collected evidence now.")
            result = self.execute(name, args)
            entry["result"] = result
            # Keep the complete SQL trace on disk. Skip query text in the context window.
            reply["result"] = ({k: v for k, v in result.items() if k != "sql"}
                               if isinstance(result, dict) else result)
            llm.dumps(reply)
            entry["ok"] = True
        except Exception as exc:
            entry["ok"] = False
            entry["error"] = reply["error"] = f"{type(exc).__name__}: {exc}"
        entry["ms"] = round((time.perf_counter() - start) * 1000, 3)
        self.calls.append(entry)
        return reply, entry["ok"]


def answer(task, config, trace):
    cik = task["company_cik"]
    prompt = {**company_info(cik), "question": task["question"]}
    trace.update(input=prompt, calls=[])
    toolbox = Toolbox(cik, config["variant"] == "enhanced", trace["calls"])
    raw = llm.generate(model=config["model"], effort=config["effort"],
                       system=config["system"], developer=DEVELOPER, prompt=llm.dumps(prompt),
                       schema=SCHEMA, trace=trace, tools=TOOLS, dispatch=toolbox,
                       timeout=config["timeout_s"])
    output = json.loads(raw)
    trace["response"] = output
    evidence = output["evidence"]
    good = {x["number"] for x in trace["calls"] if x["ok"]}
    sources = {x["number"] for x in trace["calls"]
               if x["ok"] and x["tool"] in {"annual", "read", "search"}}
    if not output["answer"].strip() or not set(evidence) <= good or not sources.intersection(evidence):
        raise ValueError("Missing answer, invalid citations or no cited source tool")
    return {"question_id": task["question_id"], "answer": output["answer"]}
