"""Read-only 10-K tools. All CIKs, year ends and observations come from finance.db."""

import ast
import operator
import re
import sqlite3
from collections import defaultdict
from contextlib import closing
from decimal import Decimal, localcontext
from pathlib import Path

DB = Path(__file__).resolve().parent / "data" / "finance.db"

# Some aliases intentionally retrieve several related concepts. Always preserve
# the underlying tag: e.g. a different interest definition is NOT spliced in.
BALANCES = {
    "assets": ["Assets"],
    "cash": ["CashAndCashEquivalentsAtCarryingValue"],
    "current_assets": ["AssetsCurrent"],
    "current_liabilities": ["LiabilitiesCurrent"],
    "liabilities": ["Liabilities"],
    "equity": ["StockholdersEquity"],
    "deferred_current": ["ContractWithCustomerLiabilityCurrent", "DeferredRevenueCurrent"],
    "deferred_noncurrent": ["ContractWithCustomerLiabilityNoncurrent", "DeferredRevenueNoncurrent"],
    "debt_current": ["DebtCurrent", "LongTermDebtCurrent"],
    "debt_noncurrent": ["LongTermDebtNoncurrent", "LongTermDebtAndCapitalLeaseObligations",
                        "ConvertibleDebtNoncurrent", "ConvertibleLongTermNotesPayable"],
    "short_term_investments": ["ShortTermInvestments", "AvailableForSaleSecuritiesDebtSecuritiesCurrent"],
}
ALIASES = {
    **BALANCES,
    "revenue": ["RevenueFromContractWithCustomerExcludingAssessedTax"],
    "gross_profit": ["GrossProfit"],
    "operating_income": ["OperatingIncomeLoss"],
    "net_income": ["NetIncomeLoss"],
    "profit_loss": ["ProfitLoss"],
    "pretax": ["IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest"],
    "tax": ["IncomeTaxExpenseBenefit"],
    "eps": ["EarningsPerShareDiluted"],
    "opex": ["OperatingExpenses"],
    "costs": ["CostsAndExpenses"],
    "rd": ["ResearchAndDevelopmentExpense"],
    "sales_marketing": ["SellingAndMarketingExpense"],
    "ga": ["GeneralAndAdministrativeExpense"],
    "sbc": ["AllocatedShareBasedCompensationExpense"],
    "interest": ["InterestExpense", "InterestExpenseNonoperating"],
    "cfo": ["NetCashProvidedByUsedInOperatingActivities"],
    "cfi": ["NetCashProvidedByUsedInInvestingActivities"],
    "cff": ["NetCashProvidedByUsedInFinancingActivities"],
    "capex": ["PaymentsToAcquirePropertyPlantAndEquipment"],
    "dividends": ["PaymentsOfDividendsCommonStock"],
    "buybacks": ["PaymentsForRepurchaseOfCommonStock"],
}
INSTANT_TAGS = {tag for tags in BALANCES.values() for tag in tags}
# Alternative phrases for discovery only. Each requested measurement still
# needs its own tag or explicit annual() alias.
DISCOVERY = {
    **ALIASES,
    "deferred revenue": ALIASES["deferred_current"] + ALIASES["deferred_noncurrent"]
                        + ["ContractWithCustomerLiability"],
    "long term debt": ALIASES["debt_noncurrent"] + ["LongTermDebt"],
    "debt": ALIASES["debt_current"] + ALIASES["debt_noncurrent"]
            + ["LongTermDebt", "DebtAndCapitalLeaseObligations"],
    "capital expenditures": ALIASES["capex"],
    "share repurchases": ALIASES["buybacks"],
    "stock based compensation": ALIASES["sbc"],
    "operating cash flow": ALIASES["cfo"],
    "net sales": ALIASES["revenue"],
    "net profit": ALIASES["net_income"] + ALIASES["profit_loss"],
    "marketable securities": ALIASES["short_term_investments"]
                             + ["AvailableForSaleSecuritiesDebtSecuritiesNoncurrent",
                                "AvailableForSaleSecuritiesDebtSecurities"],
}


def _open(cik, trace):
    if not isinstance(cik, str) or not re.fullmatch(r"[0-9]{1,10}", cik):
        raise ValueError("CIK must be a string of digits.")
    db = sqlite3.connect(DB.as_uri() + "?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    db.set_trace_callback(lambda sql: trace.append(" ".join(sql.split())))
    return closing(db)


def _words(text):
    chunks = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", text)
    return {w.removesuffix("s") if len(w) > 3 else w
            for w in re.findall(r"[a-z0-9]+", chunks.lower())
            if w not in {"of", "and", "in", "to", "the", "for", "from", "with"}}


def metrics(cik, query, limit=15):
    """Rank the company's actual 10-K tags by exact match, aliases and term coverage."""
    if not isinstance(query, str) or not query.strip() or len(query) > 240:
        raise ValueError("Provide up to 240 characters of metric keywords.")
    if type(limit) is not int or not 1 <= limit <= 40:
        raise ValueError("limit must be 1..40.")
    trace = []
    with _open(cik, trace) as db:
        rows = db.execute("""
            SELECT fact_name, unit, MAX(end_date) AS last
            FROM financial_facts
            WHERE cik=? AND form_type='10-K' AND fiscal_period='FY'
            GROUP BY fact_name, unit
        """, (cik,)).fetchall()
    terms = _words(query)
    boosts = defaultdict(int)
    for phrase, tags in DISCOVERY.items():
        tokens = _words(phrase)
        if tokens <= terms:
            for tag in tags:
                boosts[tag] = max(boosts[tag], len(tokens))
    ranked = []
    for name, unit, last in rows:
        words = _words(name)
        hits = len(words & terms)
        exact = name.lower() == query.strip().lower()
        if hits or name in boosts or exact:
            score = (exact, max(hits, boosts[name]), last, boosts[name], hits, -len(words))
            ranked.append((score, [name, unit, last]))
    ranked.sort(key=lambda pair: pair[0], reverse=True)
    return {"cik": cik, "columns": ["tag", "unit", "last_end_in_10K"],
            "matches": [row for _, row in ranked[:limit]], "sql": trace}


def _ends(db, cik, years):
    row = db.execute("""
        SELECT c.name, c.fiscal_year_end, MAX(f.report_date)
        FROM companies c JOIN filings f ON c.cik=f.cik
        WHERE c.cik=? AND f.form='10-K' GROUP BY c.cik
    """, (cik,)).fetchone()
    if not row:
        raise ValueError("No annual filing metadata for that CIK.")
    name, mmdd, latest = row
    # All six companies in the snapshot use fixed month/day fiscal year ends.
    if latest[5:].replace("-", "") != mmdd:
        raise ValueError("Fiscal year end is inconsistent with the latest 10-K.")
    if type(years) is int and 1 <= years <= 10:
        final = int(latest[:4])
        years = list(range(final - years + 1, final + 1))
    if not (isinstance(years, list) and 1 <= len(years) <= 10 and
            all(type(y) is int and 1900 <= y <= 2100 for y in years)):
        raise ValueError("years must be a count (1..10) or a list of fiscal end years.")
    return name, [f"{y}-{mmdd[:2]}-{mmdd[2:]}" for y in sorted(set(years))]


def _select(rows, instant, warnings):
    """Choose one observation for a single company/concept/unit/end date."""
    label = f"{rows[0]['fact_name']} {rows[0]['end_date']}"
    if instant:
        valid = [r for r in rows if not r["frame"] or r["frame"].endswith("I")]
    else:
        # FY is a filing label, not the duration of a flow. Never fill a
        # missing annual observation from an unframed cash flow or Q4 result.
        valid = [r for r in rows if re.fullmatch(r"CY\d{4}", r["frame"] or "")]
    if not valid:
        warnings.append(f"{label}: period not verified, omitted. Consult 10-K.")
        return None
    date = max(r["filed_date"] for r in valid)
    recent = [r for r in valid if r["filed_date"] == date]
    if len({r["fact_value"] for r in recent}) > 1:
        warnings.append(f"{label}: conflicting latest rows {[r['id'] for r in recent]}, omitted.")
        return None
    chosen = recent[0]
    other = [(r["id"], r["fact_value"]) for r in rows
             if r["fact_value"] != chosen["fact_value"]
             and (not r["frame"] or r in valid)]
    if other:
        warnings.append(f"{label}: chose latest verified 10-K row {chosen['id']}, "
                        f"other values (id,value) {other}. Verify in filing.")
    return chosen


def annual(cik, names, years=3):
    """Fetch fiscal-end balances and provable full-year flows in original units."""
    if not (isinstance(names, list) and 1 <= len(names) <= 12 and
            all(isinstance(n, str) and re.fullmatch(r"[A-Za-z0-9_ ]{1,200}", n)
                and n.strip() for n in names)):
        raise ValueError("Pass 1..12 metric names or aliases as strings.")
    requested = {}
    for name in names:
        key = "_".join(name.lower().strip().split())
        requested[name] = ALIASES.get(key, [name.strip()])
    tags = sorted({tag for values in requested.values() for tag in values})
    trace, warnings = [], []
    with _open(cik, trace) as db:
        company, ends = _ends(db, cik, years)
        # Keep other periods to establish whether an unfamiliar tag is an
        # instant measure. Values are only returned for requested dates.
        rows = db.execute(f"""
            SELECT id, fact_category, fact_name, unit, fact_value, end_date,
                   frame, filed_date, accession_number
            FROM financial_facts WHERE cik=? AND form_type='10-K'
              AND fiscal_period='FY' AND fact_value IS NOT NULL
              AND COALESCE(dimension_segment,'')=''
              AND COALESCE(dimension_geography,'')=''
              AND fact_name COLLATE NOCASE IN ({','.join('?' for _ in tags)})
            ORDER BY fact_category, fact_name, unit, end_date, filed_date DESC
        """, [cik, *tags]).fetchall()
    groups = defaultdict(lambda: defaultdict(list))
    frames = defaultdict(set)
    for r in rows:
        key = r["fact_category"], r["fact_name"], r["unit"]
        if r["frame"]:
            frames[key].add(r["frame"])
        if r["end_date"] in ends:
            groups[key][r["end_date"]].append(r)
    series, filings = [], {}
    for key, periods in groups.items():
        namespace, tag, unit = key
        instant = tag in INSTANT_TAGS or bool(frames[key]) and all(
            f.endswith("I") for f in frames[key])
        points = []
        for end, candidates in periods.items():
            row = _select(candidates, instant, warnings)
            if row is None:
                continue
            source = row["accession_number"]
            if source not in filings:
                filings[source] = [len(filings), row["filed_date"]]
            value = row["fact_value"]
            points.append([end, int(value) if value.is_integer() else value, row["id"],
                           row["frame"] or None, filings[source][0]])
        if points:
            series.append({"tag": tag, "namespace": namespace, "unit": unit,
                           "period": "instant" if instant else "annual", "points": points})
    found = {s["tag"].lower() for s in series}
    missing = [key for key, tags in requested.items() if not any(t.lower() in found for t in tags)]
    if missing:
        warnings.append(f"No verified rows for {missing}. Missing is not zero. Try metrics or 10-K.")
    if ALIASES["revenue"][0].lower() in found:
        warnings.append("Contract revenue may exclude other sources. Check total revenue in 10-K.")
    return {"cik": cik, "company": company, "ends": ends,
            "point_columns": ["end", "value", "fact_id", "frame", "filing_index_0_based"],
            "series": series, "filings_10K": [[acc, date] for acc, (_, date) in filings.items()],
            "warnings": warnings, "sql": trace}


_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.UAdd: operator.pos, ast.USub: operator.neg}


def _number(node, expr):
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        value = Decimal(ast.get_source_segment(expr, node))
        if value.is_finite() and -100 <= value.adjusted() <= 100:
            return value
        raise ValueError("Number out of range.")
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_number(node.operand, expr))
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        left, right = _number(node.left, expr), _number(node.right, expr)
        if isinstance(node.op, ast.Div) and right == 0:
            raise ZeroDivisionError
        return _OPS[type(node.op)](left, right)
    raise ValueError("Use only +, -, *, / and parentheses.")


def calculate(expressions):
    """Evaluate bounded decimal arithmetic, preserving individual tool errors."""
    if not isinstance(expressions, list) or not 1 <= len(expressions) <= 20:
        raise ValueError("Pass a list of 1..20 arithmetic expression strings.")
    results = []
    with localcontext() as ctx:
        ctx.prec = 32
        for expr in expressions:
            try:
                if not isinstance(expr, str) or not re.fullmatch(r"[0-9.eE+*/() \t-]{1,160}", expr):
                    raise ValueError("Expected a numeric expression of at most 160 characters.")
                text = expr.strip()
                result = _number(ast.parse(text, mode="eval").body, text)
                if not -100 <= result.adjusted() <= 100:
                    raise ValueError("Result out of range.")
                value = int(result) if result == int(result) else float(result)
                results.append({"expression": expr, "value": value})
            except ZeroDivisionError:
                results.append({"expression": expr, "error": "Division by zero."})
            except (ArithmeticError, SyntaxError, ValueError) as exc:
                results.append({"expression": expr, "error": str(exc)})
    return {"results": results}
