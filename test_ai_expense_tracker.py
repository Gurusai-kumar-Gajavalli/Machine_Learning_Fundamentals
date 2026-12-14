"""
Unit tests for AI-Powered Personal Expense Tracker v2.0 (Module 05).
Run with: python -m unittest test_ai_expense_tracker.py -v
"""

import tempfile
import unittest
from datetime import datetime
from pathlib import Path

from ai_expense_tracker import (
    SEED_TRAINING_DATA,
    ExpenseCategorizer,
    add_expense,
    compute_summary,
    delete_expense,
    detect_anomalies,
    export_to_csv,
    forecast_monthly_spend,
    generate_local_ai_insights,
    load_expenses,
    parse_natural_language_expense,
    save_expenses,
)


class TestAIExpenseTracker(unittest.TestCase):
    def setUp(self):
        self.categorizer = ExpenseCategorizer(SEED_TRAINING_DATA)
        self.expenses = []
        add_expense(self.expenses, 180.0, "Food", "Lunch biryani", "2026-11-10")
        add_expense(self.expenses, 120.0, "Transport", "Metro ticket", "2026-11-10")
        add_expense(self.expenses, 220.0, "Food", "Coffee and snacks", "2026-11-11")
        add_expense(self.expenses, 190.0, "Utilities", "Mobile recharge", "2026-11-11")
        add_expense(self.expenses, 4500.0, "Shopping", "Wireless headphones", "2026-11-12")

    def test_naive_bayes_auto_categorizer(self):
        cat_food, conf_food = self.categorizer.predict("Ordered pizza and coffee")
        cat_trans, _ = self.categorizer.predict("Uber cab to airport")
        cat_edu, _ = self.categorizer.predict("Python machine learning course")
        self.assertEqual(cat_food, "Food")
        self.assertGreater(conf_food, 0.4)
        self.assertEqual(cat_trans, "Transport")
        self.assertEqual(cat_edu, "Education")

    def test_online_learning_improves_prediction(self):
        for _ in range(4):
            self.categorizer.train_one("hostel laundry iron service", "Utilities")
        cat, _ = self.categorizer.predict("hostel laundry")
        self.assertEqual(cat, "Utilities")

    def test_natural_language_parser(self):
        ref = datetime(2026, 11, 12)
        parsed = parse_natural_language_expense(
            "Spent Rs 340 on Uber cab ride yesterday", self.categorizer, reference_date=ref
        )
        self.assertEqual(parsed["amount"], 340.0)
        self.assertEqual(parsed["date"], "2026-11-11")
        self.assertEqual(parsed["category"], "Transport")

    def test_anomaly_detection(self):
        anomalies = detect_anomalies(self.expenses, z_threshold=1.5)
        self.assertEqual(len(anomalies), 1)
        self.assertEqual(anomalies[0][0]["description"], "Wireless headphones")

    def test_forecast_and_local_insights(self):
        projected = forecast_monthly_spend(self.expenses)
        # Span is 3 days (Nov 10 to Nov 12), total = 5210 -> 30-day pace = 52100.0
        self.assertEqual(projected, 52100.0)
        tips = generate_local_ai_insights(self.expenses)
        self.assertTrue(any("Shopping" in t for t in tips))
        self.assertTrue(any("Unusual Spend Alert" in t for t in tips))

    def test_persistence_and_csv_export(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            json_path = Path(tmpdir) / "expenses.json"
            csv_path = Path(tmpdir) / "expenses.csv"
            save_expenses(self.expenses, json_path)
            reloaded = load_expenses(json_path)
            self.assertEqual(reloaded, self.expenses)

            export_to_csv(reloaded, csv_path)
            self.assertTrue(csv_path.exists())
            self.assertEqual(len(csv_path.read_text(encoding="utf-8").strip().splitlines()), 6)
            self.assertTrue(delete_expense(reloaded, 1))
            self.assertEqual(compute_summary(reloaded)["count"], 4)


if __name__ == "__main__":
    unittest.main()
