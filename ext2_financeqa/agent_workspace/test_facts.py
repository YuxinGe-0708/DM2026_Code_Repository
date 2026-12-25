"""Regression tests on the supplied training companies and synthetic inputs."""

import json
import sqlite3
import unittest
from contextlib import closing

import facts


class FactsTest(unittest.TestCase):
    def test_noncalendar_fiscal_year_and_parent(self):
        result = facts.annual("1640147", ["revenue", "net_income", "profit_loss", "eps"])
        series = {s["tag"]: s for s in result["series"]}
        revenue = series["RevenueFromContractWithCustomerExcludingAssessedTax"]
        self.assertEqual(result["ends"], ["2023-01-31", "2024-01-31", "2025-01-31"])
        self.assertEqual([p[1] for p in revenue["points"]], [2065659000, 2806489000, 3626396000])
        self.assertEqual(revenue["points"][-1][3], "CY2024")
        self.assertEqual(series["EarningsPerShareDiluted"]["unit"], "USD/shares")
        self.assertNotEqual(series["NetIncomeLoss"]["points"][-1][1],
                            series["ProfitLoss"]["points"][-1][1])

    def test_q4_inside_annual_filing(self):
        # The same period end has both a $702m Q4 and a $2,666m annual value.
        result = facts.annual("702165", ["net_income"], [2018])
        self.assertEqual(len(result["series"][0]["points"]), 1)
        self.assertEqual(result["series"][0]["points"][0][1], 2666000000)
        self.assertEqual(result["series"][0]["period"], "annual")

    def test_unframed_balance_but_no_unframed_flow(self):
        result = facts.annual("1373715", ["cash"], 1)
        series = result["series"][0]
        self.assertEqual(series["period"], "instant")
        self.assertEqual(series["points"][0][:2], ["2024-12-31", 2304000000])
        self.assertIsNone(series["points"][0][3])
        self.assertIsNone(facts._select([{"frame": "", "fact_name": "Sales",
                                          "end_date": "2020-12-31"}], False, []))

    def test_revision_and_sql_replay(self):
        result = facts.annual("1373715", ["PaymentsToAcquireBusinessesNetOfCashAcquired"], [2023])
        self.assertIn("latest verified", result["warnings"][0])
        _, amount, fact_id, _, index = result["series"][0]["points"][0]
        self.assertEqual(amount, 279000000)
        with closing(sqlite3.connect(facts.DB.as_uri() + "?mode=ro", uri=True)) as db:
            db.row_factory = sqlite3.Row
            rows = list(db.execute(result["sql"][-1]))
        row = next(r for r in rows if r["id"] == fact_id)
        self.assertEqual(result["filings_10K"][index], [row["accession_number"], row["filed_date"]])
        self.assertEqual(row["fact_value"], amount)
        json.dumps(result, allow_nan=False)

    def test_missing_vs_zero(self):
        result = facts.annual("1682852", ["dividends", "buybacks"], 1)
        self.assertIn("dividends", result["warnings"][0])
        self.assertEqual(len(result["series"]), 1)
        self.assertEqual(result["series"][0]["points"][0][1], 0)

    def test_metric_lookup(self):
        cases = [("deferred revenue", "ContractWithCustomerLiabilityCurrent"),
                 ("long term debt", "ConvertibleLongTermNotesPayable"),
                 ("operating expenses", "OperatingExpenses"),
                 ("rd", "ResearchAndDevelopmentExpense")]
        for query, expected in cases:
            matches = facts.metrics("1373715", query, limit=1)["matches"]
            self.assertEqual([r[0] for r in matches], [expected])

    def test_arithmetic(self):
        exprs = ["(12123 / 12156 - 1) * 100", "0.1+0.2", "-1e3*2", "1/0", "0/0",
                 "3**4", "2//3", "1e999999", "(1).__class__", "sum([1])", "x", "1+"]
        rows = facts.calculate(exprs)["results"]
        self.assertAlmostEqual(rows[0]["value"], (12123 / 12156 - 1) * 100)
        self.assertEqual(rows[1]["value"], 0.3)
        self.assertEqual(rows[2]["value"], -2000)
        self.assertTrue(all("error" in row for row in rows[3:]))
        json.dumps(rows, allow_nan=False)

    def test_bad_input(self):
        with self.assertRaises(ValueError):
            facts.annual("1373715", ["cash"], 0)
        with self.assertRaises(ValueError):
            facts.annual("1373715", ["' OR 1=1 --"])
        with self.assertRaises(ValueError):
            facts.metrics("' OR 1=1 --", "expense")
        with self.assertRaises(ValueError):
            facts.calculate("1+1")


if __name__ == "__main__":
    unittest.main()
