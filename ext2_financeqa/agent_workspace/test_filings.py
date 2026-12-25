"""Index and retrieval checks using only synthetic examples and train issuers."""
import unittest
from contextlib import closing

import filings


class FilingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not filings.INDEX.exists():
            filings.prepare()

    def test_visible_text(self):
        reader = filings.ReportHTML()
        reader.feed("""<body><div style="display: none"><ix:hidden>Secret</ix:hidden></div>
                   <div>Net&nbsp;income <span>grew</span>.</div><hr>
                   <table><tr><td>Change</td><td>$</td><td>(3</td><td>)</td></tr>
                   <tr><td>Margin</td><td>20</td><td>%</td></tr></table></body>""")
        reader.close()
        self.assertEqual(reader.blocks, [(1, "Net income grew."),
                                         (2, ["Change | $(3)", "Margin | 20%"])])

    def test_table_continuation(self):
        rows = ["December 31,", "2024 | 2023", "Assets", "Current assets:"]
        rows += ["Cash | $123 | $100"] * 50 + ["Current liabilities:", "Debt | $10 | $11"]
        parts = list(filings._table(rows))
        self.assertGreater(len(parts), 1)
        self.assertTrue(parts[-1].startswith("December 31,\n2024 | 2023"))
        self.assertNotIn("Current assets:", parts[-1])
        self.assertIn("Debt | $10 | $11", parts[-1])

    def test_scope_date_and_refs(self):
        for enhanced in (False, True):
            for year in (None, 2024):
                hits = filings.search("1640147", "market risk", year, 4, enhanced)
                self.assertEqual(len(hits), 4)
                for hit in hits:
                    self.assertEqual(hit["file"], f"1640147/snow-{year or 2025}0131.htm")
                    self.assertEqual(filings.read("1640147", hit["ref"], 0), [hit])
        with self.assertRaises(ValueError):
            filings.search("1640147", "market risk", 2022)
        with self.assertRaises(ValueError):
            filings.read("1373715", "2025:1")
        with self.assertRaises(ValueError):
            filings.read("1640147", "../../invalid")

    def test_train_retrieval(self):
        hits = filings.search("1682852", "market risk")
        self.assertEqual(hits[0]["section"], "Item 7A")
        self.assertIn("currency", " ".join(r["text"] for r in hits).lower())
        hits = filings.search("702165", "revenue ton miles")
        self.assertTrue(any("Revenue per thousand revenue ton miles" in r["text"]
                            and "2024 | 2023" in r["text"] for r in hits))
        self.assertEqual(filings.search("1373715", "xyzzystockxyzzy"), [])

    def test_database_is_read_only(self):
        with closing(filings._connect()) as con:
            with self.assertRaises(filings.sqlite3.OperationalError):
                con.execute("CREATE TABLE fail_here (id INTEGER)")


if __name__ == "__main__":
    unittest.main()
