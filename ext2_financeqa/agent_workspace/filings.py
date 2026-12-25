"""Local 10-K reader. All refs and page ordinals refer to the supplied HTML.

No network or answer files are used. Both retrieval modes share the same
passages, so a ranking comparison does not also change the available evidence.
"""
from __future__ import annotations

import json
import re
import sqlite3
import time
from contextlib import closing
from html.parser import HTMLParser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPORTS = ROOT / "data" / "filings"
INDEX = ROOT / "artifacts" / "filings.sqlite"


def _clean(s):
    return " ".join(s.replace("\u200b", "").replace("\u00ad", "").split())


def _row(cells):
    # Inline XBRL uses separate cells for currency signs, percentages and
    # closing parentheses. Keep the relationship with the adjacent number.
    s = " | ".join(c for c in cells if c)
    s = re.sub(r"([$(]) \| ", r"\1", s)
    return re.sub(r" \| ([%)])", r"\1", s)


class ReportHTML(HTMLParser):
    """Collect visible blocks and preserve each table as a sequence of rows."""

    def __init__(self):
        super().__init__()
        self.page = 1
        self.blocks, self.parts = [], []
        self.hidden, self.rows, self.cells = [], None, []

    def _flush(self):
        text = _clean("".join(self.parts))
        self.parts.clear()
        if text and not re.fullmatch(r"(?:[A-Z]-?)?\d{1,3}|table of contents", text, re.I):
            self.blocks.append((self.page, text))

    def handle_starttag(self, tag, attrs):
        if tag in ("br", "hr", "img", "meta", "link", "input", "wbr", "col"):
            if not self.hidden and tag == "hr":
                self._flush()
                self.page += 1
            elif not self.hidden and tag == "br":
                self.parts.append(" ")
            return
        if self.hidden:
            if tag == self.hidden[-1]:
                self.hidden.append(tag)
            return
        if tag in ("head", "ix:header", "ix:hidden", "script", "style") or re.search(
                r"display\s*:\s*none", dict(attrs).get("style") or "", re.I):
            self.hidden.append(tag)
        elif tag == "table":
            self._flush()
            self.rows = []
        elif tag in ("div", "p", "li"):
            if self.rows is None:
                self._flush()
            else:
                self.parts.append(" ")
        elif tag == "tr":
            self.cells = []
        elif tag in ("td", "th"):
            self.parts.clear()

    def handle_endtag(self, tag):
        if self.hidden:
            if self.hidden[-1] == tag:
                self.hidden.pop()
        elif tag in ("td", "th"):
            self.cells.append(_clean("".join(self.parts)))
            self.parts.clear()
        elif tag == "tr" and self.rows is not None:
            row = _row(self.cells)
            if row:
                self.rows.append(row)
        elif tag == "table":
            if self.rows:
                self.blocks.append((self.page, self.rows))
            self.rows = None
            self.parts.clear()
        elif tag in ("div", "p", "li", "body") and self.rows is None:
            self._flush()

    def handle_data(self, data):
        if not self.hidden:
            self.parts.append(data)


def _pieces(s, size=950):
    """Prefer sentence boundaries, falling back to a word boundary."""
    while len(s) > size:
        cut = s.rfind(". ", size // 2, size) + 1
        if not cut:
            cut = s.rfind(" ", 0, size)
        if cut <= 0:
            cut = size
        yield s[:cut]
        s = s[cut:].lstrip()
    if s:
        yield s


def _table(rows):
    # Repeat the header on continuation passages. Stop before the first
    # numerical data row. Limit look-ahead for tables without header rows.
    h = 0
    for i, row in enumerate(rows[:5], 1):
        years = re.search(r"\b(?:19|20)\d\d\b", row)
        units = re.search(r"\b(?:millions|thousands|billions|percent change)\b", row, re.I)
        stripped = re.sub(r"\b(?:19|20)\d\d\b|\b\d\d?\b(?=,)", "", row)
        if re.search(r"\d", stripped) or len(row) > 155:
            break
        if years or units:
            h = i
    if h >= len(rows):
        h = 0
    lines = rows[:h]
    for row in rows[h:]:
        if len(lines) > h and len("\n".join(lines + [row])) > 840:
            yield from _pieces("\n".join(lines))
            lines = rows[:h]
        lines.append(row)
    yield from _pieces("\n".join(lines))


ITEM = re.compile(r"^item\s*(1[0-6]|[1-9])[ .]?([ABC])?\b", re.I)


def _passages(blocks):
    section, pending, last = "", "", None
    for page, block in blocks:
        tabular = isinstance(block, list)
        sample = block[0] if tabular else block
        match = ITEM.match(sample)
        heading = match and len(sample) < 180 and not (tabular and len(block) > 3)
        if pending and (heading or page != last):
            yield last, section, pending, 0
            pending = ""
        if heading:
            section = "Item " + match[1] + (match[2] or "").upper()
        last = page
        if tabular:
            for part in _table(block):
                yield page, section, pending + part, 1
                pending = ""
        else:
            text = pending + block
            pending = ""
            if len(text) < 170 or heading:
                pending = text + "\n"
            else:
                for part in _pieces(text):
                    yield page, section, part, 0
    if pending:
        yield last, section, pending, 0


def prepare():
    """Rebuild the deterministic dual FTS5 index via a temporary file."""
    started = time.perf_counter()
    INDEX.parent.mkdir(parents=True, exist_ok=True)
    temp = INDEX.with_suffix(".tmp")
    temp.unlink(missing_ok=True)
    reports = {}
    with closing(sqlite3.connect(temp)) as con:
        con.executescript("""
            CREATE TABLE blocks(
                id INTEGER PRIMARY KEY, cik TEXT, year INTEGER, file TEXT,
                seq INTEGER, page INTEGER, section TEXT, text TEXT, tab INTEGER,
                UNIQUE(cik,year,seq)
            );
            CREATE VIRTUAL TABLE plain USING fts5(text, content='blocks', content_rowid='id');
            CREATE VIRTUAL TABLE stem USING fts5(text,section,content='blocks',
                content_rowid='id',tokenize='porter unicode61');
        """)
        for path in sorted(REPORTS.glob("*/*.htm")):
            year = int(path.stem.split("-")[-1][:4])
            cik = path.parent.name
            parser = ReportHTML()
            parser.feed(path.read_text(encoding="utf-8"))
            parser.close()
            passages = list(_passages(parser.blocks))
            if not passages:
                raise ValueError(f"Empty HTML: {path.name}")
            con.executemany("INSERT INTO blocks VALUES(NULL,?,?,?,?,?,?,?,?)", (
                (cik, year, path.relative_to(REPORTS).as_posix(), i, page, section, text.strip(), tab)
                for i, (page, section, text, tab) in enumerate(passages, 1)))
            reports[path.name] = {"pages": parser.page, "blocks": len(passages),
                                  "table_blocks": sum(t[3] for t in passages)}
        for table in ("plain", "stem"):
            con.execute(f"INSERT INTO {table}({table}) VALUES('rebuild')")
        con.commit()
    temp.replace(INDEX)
    return {"reports": reports, "blocks": sum(r["blocks"] for r in reports.values()),
            "bytes": INDEX.stat().st_size, "seconds": round(time.perf_counter() - started, 4)}


def _connect():
    if not INDEX.exists():
        raise FileNotFoundError("Run filings.prepare() first.")
    con = sqlite3.connect(INDEX.as_uri() + "?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    return con


def _hit(row):
    # page = 1-based HTML page, not necessarily the printed footer.
    return {"ref": f"{row['year']}:{row['seq']}", "file": row["file"], "page": row["page"],
            "section": row["section"], "text": row["text"]}


def read(cik, ref, radius=2):
    """Expand a search hit to its neighboring blocks within the same report."""
    if not re.fullmatch(r"\d{4}:\d{1,6}", str(ref)) or not 0 <= int(radius) <= 5:
        raise ValueError("Use an existing search ref (YYYY:index), radius 0..5.")
    year, seq = map(int, ref.split(":"))
    with closing(_connect()) as con:
        rows = con.execute("""SELECT * FROM blocks WHERE cik=? AND year=?
            AND seq BETWEEN ? AND ? ORDER BY seq""",
            (str(cik), year, seq - int(radius), seq + int(radius))).fetchall()
    if not any(r["seq"] == seq for r in rows):
        raise ValueError("Unknown ref for this company.")
    return [_hit(r) for r in rows]


STOP = set("""a an the and or to of in on with their our for from by is are was were it has have
what which how did do does where who why about over as company companies its more most
been during year years period recent recently overall major primary important this that""".split())


def _tokens(text):
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOP and len(t) > 1]


def _rerank(row, terms, best):
    """Balance rare-term BM25, term and phrase coverage, and source quality."""
    body = row["text"]
    tokens = _tokens(body)
    vocabulary = {t.rstrip("s") for t in tokens + _tokens(row["section"])}
    matched = sum(t.rstrip("s") in vocabulary for t in terms)
    phrases = set(zip(tokens, tokens[1:]))
    pairs = sum(p in phrases for p in zip(terms, terms[1:]))
    score = -row["rank"] / best + 1.25 * matched / len(terms)
    score += 0.6 * pairs / max(1, len(terms) - 1)
    if "market" in terms and {"risk", "risks"}.intersection(terms) and row["section"] == "Item 7A":
        score += 1.2
    if row["section"] == "Item 7" and re.search(r"\d", body):
        score += 0.12
    if row["tab"] and re.search(r"(?:19|20)\d\d", body):
        score += 0.08
    if row["page"] < 4 and body.lower().count("item") >= 2:
        score *= 0.25
    if len(body) < 120:
        score *= 0.65
    return score


def search(cik, query, year=None, limit=5, enhanced=True):
    """Rank local passages by keyword OR. The latest 10-K is used by default."""
    limit = int(limit)
    terms = list(dict.fromkeys(_tokens(str(query))))[:24]
    if not terms or not 1 <= limit <= 8:
        raise ValueError("Supply English keywords and limit 1..8.")
    table = "stem" if enhanced else "plain"
    expr = " OR ".join(f'"{t}"' for t in terms)
    with closing(_connect()) as con:
        years = [r[0] for r in con.execute(
            "SELECT DISTINCT year FROM blocks WHERE cik=? ORDER BY year DESC", (str(cik),))]
        if not years or (year is not None and int(year) not in years):
            raise ValueError(f"Available report years for CIK {cik}: {years}")
        year = int(year) if year is not None else years[0]
        rows = con.execute(f"""
            SELECT b.*, bm25({table}) AS rank FROM {table}
            JOIN blocks b ON b.id={table}.rowid
            WHERE {table} MATCH ? AND b.cik=? AND b.year=?
            ORDER BY rank, b.seq LIMIT ?
        """, (expr, str(cik), year, 150 if enhanced else limit)).fetchall()
    if enhanced and rows:
        best = max(-rows[0]["rank"], 1e-12)
        rows.sort(key=lambda r: -_rerank(r, terms, best))
    hits, seen = [], set()
    for row in rows:
        body = row["text"]
        if enhanced and body in seen:
            continue
        seen.add(body)
        hits.append(_hit(row))
        if len(hits) == limit:
            break
    return hits


if __name__ == "__main__":
    print(json.dumps(prepare(), indent=2))
