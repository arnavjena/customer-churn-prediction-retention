"""Checks use small examples and the published tables. No network required."""

import unittest
from io import StringIO

import joblib
import pandas as pd

from customers import DAY, snapshot
from policy import compare, plan
from score import shortlist
from train import F, predict


class RetentionTests(unittest.TestCase):
    def setUp(self):
        self.a = pd.DataFrame(
            {
                "risk": [0.8, 0.6, 0.2],
                "net_basket": [10.0, 250.0, 300.0],
                "left": [1, 0, 1],
            }
        )

    def test_value_beats_risk(self):
        self.assertEqual(plan(self.a, 1).index.tolist(), [1])

    def test_cost_once(self):
        self.assertAlmostEqual(plan(self.a, 1).expected.iloc[0], 7.0)

    def test_no_effect(self):
        self.assertTrue(plan(self.a, save=0).empty)

    def test_invalid_input(self):
        with self.assertRaises(ValueError):
            plan(self.a, cost=-1)

    def test_labels_do_not_change_selection(self):
        self.assertEqual(
            plan(self.a).index.tolist(), plan(self.a.assign(left=0)).index.tolist()
        )

    def test_time_boundaries(self):
        t = pd.Timestamp("2011-06-01")
        s = pd.DataFrame(
            dict(
                id=[1] * 4,
                Invoice=[1, 2, 3, 4],
                amount=[80, 40, 1000, 2000],
                StockCode=["12345"] * 4,
                InvoiceDate=[t + d * DAY for d in [-180, -20, 0, 90]],
            )
        )
        x = snapshot(s, s.iloc[:0], t)
        self.assertEqual(x.iloc[0].orders, 2)
        self.assertEqual(x.iloc[0].spend, 120)
        self.assertEqual(x.iloc[0].left, 0)
        self.assertEqual(snapshot(s.drop(2), s.iloc[:0], t).iloc[0].left, 1)

    def test_benchmark(self):
        x = pd.read_csv("reports/september.csv")
        a = compare(x).iloc[0]
        self.assertEqual((a.contacted, a.lapsed), (150, 56))
        self.assertAlmostEqual(a.net, 626.8059)

    def test_queue(self):
        x = pd.read_csv("reports/december.csv")
        self.assertNotIn("left", x)
        self.assertEqual(
            plan(x).case.tolist(), pd.read_csv("reports/shortlist.csv").case.tolist()
        )

    def test_future_sale_cannot_make_a_stale_export_look_current(self):
        csv = StringIO(
            "Invoice,StockCode,Quantity,Price,Customer ID,InvoiceDate\n"
            "1,12345,1,100,7,2011-01-01\n"
            "2,12345,1,120,7,2011-10-22\n"
            "3,12345,1,125,7,2011-11-10\n"
            "4,12345,1,200,7,2011-12-02\n"
        )
        with self.assertRaisesRegex(ValueError, "180 days"):
            shortlist(csv, "2011-12-01", 150)

    def test_break_even_on_the_same_150_contacts(self):
        september = pd.read_csv("reports/september.csv")
        selected = plan(september)
        contribution = (selected.left * selected.net_basket).sum() * 0.35
        self.assertAlmostEqual(525 / contribution, 0.09116, places=4)
        self.assertLess(contribution * 0.09, 525)
        self.assertGreater(contribution * 0.10, 525)

    def test_pipeline(self):
        m = joblib.load("model.joblib")
        p = predict(m, pd.DataFrame([{k: 1.0 for k in F}]))[0]
        self.assertTrue(0 <= p <= 1)


if __name__ == "__main__":
    unittest.main()
