"""
Module 05: AI Tools & Mini Project — AI-Powered Personal Expense Tracker (v2.0)

An AI-enhanced upgrade of the Module 02 Personal Expense Tracker featuring:
  1. Natural Language Expense Entry (e.g., "Spent 350 on Uber to station")
  2. Built-in Naive Bayes ML Auto-Categorizer (zero external dependencies; learns from new entries)
  3. Statistical Anomaly Detection (flags unusually high spending per category)
  4. Monthly Spend Forecasting & Local AI Budget Coach
  5. Optional Gemini API Integration (set GEMINI_API_KEY env var for live LLM financial advice)
  6. Full CRUD, Category Filtering, Summary Analytics, CSV Export, and JSON Persistence
"""

import csv
import json
import math
import os
import re
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path

DEFAULT_DATA_FILE = Path("expenses.json")
CATEGORIES = [
    "Food",
    "Transport",
    "Utilities",
    "Entertainment",
    "Education",
    "Shopping",
    "Health",
    "Other",
]

# Starter labeled corpus for the Naive Bayes expense auto-categorizer
SEED_TRAINING_DATA = [
    ("lunch at cafe", "Food"),
    ("dinner with friends restaurant", "Food"),
    ("coffee and croissant breakfast", "Food"),
    ("supermarket groceries vegetables fruits milk", "Food"),
    ("pizza burger biryani swiggy zomato delivery", "Food"),
    ("snacks tea bakery", "Food"),
    ("uber cab ride to airport", "Transport"),
    ("ola auto rickshaw commute", "Transport"),
    ("metro train bus pass ticket", "Transport"),
    ("petrol diesel fuel refill bike car", "Transport"),
    ("flight train booking irctc", "Transport"),
    ("parking toll fee", "Transport"),
    ("electricity power bill monthly", "Utilities"),
    ("wifi broadband internet recharge", "Utilities"),
    ("mobile phone postpaid prepaid bill", "Utilities"),
    ("water gas cylinder rent maintenance", "Utilities"),
    ("netflix spotify prime video subscription", "Entertainment"),
    ("movie cinema tickets popcorn", "Entertainment"),
    ("concert bowling gaming steam", "Entertainment"),
    ("python machine learning textbook book", "Education"),
    ("udemy coursera online course certification fee", "Education"),
    ("notebook stationery exam registration college", "Education"),
    ("amazon flipkart headphones mouse keyboard", "Shopping"),
    ("shoes shirt jeans jacket clothing mall", "Shopping"),
    ("backpack watch accessories gift", "Shopping"),
    ("pharmacy medicine tablets doctor clinic", "Health"),
    ("gym membership fitness protein checkup", "Health"),
]


class ExpenseCategorizer:
    """Lightweight Multinomial Naive Bayes text classifier with Laplace smoothing."""

    def __init__(self, seed_data=None):
        self.class_counts = Counter()
        self.word_counts = defaultdict(Counter)
        self.total_words = Counter()
        self.vocab = set()
        if seed_data:
            for text, label in seed_data:
                self.train_one(text, label)

    @staticmethod
    def tokenize(text):
        return re.findall(r"[a-z]+", text.lower())

    def train_one(self, text, label):
        tokens = self.tokenize(text)
        if not tokens:
            return
        self.class_counts[label] += 1
        for tok in tokens:
            self.word_counts[label][tok] += 1
            self.total_words[label] += 1
            self.vocab.add(tok)

    def predict(self, text):
        """Return (best_category, confidence_0_to_1) for a free-text description."""
        tokens = self.tokenize(text)
        if not tokens or not self.class_counts:
            return "Other", 0.0

        total_docs = sum(self.class_counts.values())
        vocab_size = max(1, len(self.vocab))
        log_scores = {}

        for label, doc_count in self.class_counts.items():
            log_prob = math.log(doc_count / total_docs)
            denom = self.total_words[label] + vocab_size
            for tok in tokens:
                log_prob += math.log((self.word_counts[label][tok] + 1) / denom)
            log_scores[label] = log_prob

        # Softmax over log-scores to compute normalized confidence
        max_log = max(log_scores.values())
        exp_scores = {lbl: math.exp(score - max_log) for lbl, score in log_scores.items()}
        total_exp = sum(exp_scores.values())

        best_label = max(exp_scores, key=exp_scores.get)
        confidence = exp_scores[best_label] / total_exp
        return best_label, round(confidence, 3)


def parse_natural_language_expense(text, categorizer, reference_date=None):
    """
    Parse a natural-language expense string into structured fields.
    Example: "Spent 450 on Uber ride to airport yesterday"
    Returns: dict(amount, category, confidence, description, date)
    """
    if reference_date is None:
        reference_date = datetime.now()

    cleaned = text.strip()
    if not cleaned:
        raise ValueError("Input cannot be empty.")

    # Extract first positive number (supports optional currency symbols & commas)
    match = re.search(r"(?:rs\.?|inr|\$)?\s*(\d+(?:,\d{3})*(?:\.\d{1,2})?)", cleaned, re.IGNORECASE)
    if not match:
        raise ValueError("Could not find a valid numeric amount in your sentence.")

    amount = float(match.group(1).replace(",", ""))
    if amount <= 0:
        raise ValueError("Amount must be greater than 0.")

    # Extract relative or explicit date
    lower_text = cleaned.lower()
    explicit_date = re.search(r"(\d{4}-\d{2}-\d{2})", cleaned)
    if explicit_date:
        date_str = explicit_date.group(1)
        datetime.strptime(date_str, "%Y-%m-%d")
    elif "yesterday" in lower_text:
        date_str = (reference_date - timedelta(days=1)).strftime("%Y-%m-%d")
    elif "today" in lower_text:
        date_str = reference_date.strftime("%Y-%m-%d")
    else:
        date_str = reference_date.strftime("%Y-%m-%d")

    # Build a clean description by stripping boilerplate filler words & amount/date tokens
    desc = cleaned
    desc = re.sub(r"\d{4}-\d{2}-\d{2}", "", desc)
    desc = re.sub(r"(?:rs\.?|inr|\$)?\s*\d+(?:,\d{3})*(?:\.\d{1,2})?", "", desc, count=1, flags=re.IGNORECASE)
    desc = re.sub(r"\b(spent|paid|bought|for|on|rupees|dollars|yesterday|today)\b", "", desc, flags=re.IGNORECASE)
    desc = re.sub(r"\s+", " ", desc).strip(" ,.-")
    if not desc:
        desc = cleaned

    category, confidence = categorizer.predict(desc)
    return {
        "amount": round(amount, 2),
        "category": category,
        "confidence": confidence,
        "description": desc,
        "date": date_str,
    }


def load_expenses(filepath=DEFAULT_DATA_FILE):
    path = Path(filepath)
    if not path.exists():
        return []
    try:
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, list) else []
    except (json.JSONDecodeError, OSError):
        return []


def save_expenses(expenses, filepath=DEFAULT_DATA_FILE):
    path = Path(filepath)
    with path.open("w", encoding="utf-8") as f:
        json.dump(expenses, f, indent=2)


def add_expense(expenses, amount, category, description, date_str=None):
    if amount <= 0:
        raise ValueError("Amount must be greater than 0.")
    if not date_str:
        date_str = datetime.now().strftime("%Y-%m-%d")
    else:
        datetime.strptime(date_str, "%Y-%m-%d")

    next_id = max((e["id"] for e in expenses), default=0) + 1
    entry = {
        "id": next_id,
        "date": date_str,
        "category": category.strip() or "Other",
        "amount": round(float(amount), 2),
        "description": description.strip() or "-",
    }
    expenses.append(entry)
    return entry


def delete_expense(expenses, expense_id):
    for idx, item in enumerate(expenses):
        if item["id"] == expense_id:
            expenses.pop(idx)
            return True
    return False


def filter_by_category(expenses, category):
    target = category.strip().lower()
    return [e for e in expenses if e["category"].lower() == target]


def compute_summary(expenses):
    if not expenses:
        return {
            "count": 0,
            "total": 0.0,
            "average": 0.0,
            "highest": None,
            "by_category": {},
        }

    total = round(sum(e["amount"] for e in expenses), 2)
    average = round(total / len(expenses), 2)
    highest = max(expenses, key=lambda e: e["amount"])

    by_category = {}
    for e in expenses:
        cat = e["category"]
        by_category[cat] = round(by_category.get(cat, 0.0) + e["amount"], 2)

    return {
        "count": len(expenses),
        "total": total,
        "average": average,
        "highest": highest,
        "by_category": dict(sorted(by_category.items(), key=lambda x: x[1], reverse=True)),
    }


def detect_anomalies(expenses, z_threshold=1.5):
    """Flag unusually high expenses compared to overall mean/std using Z-scores."""
    if len(expenses) < 3:
        return []
    amounts = [e["amount"] for e in expenses]
    mean_val = sum(amounts) / len(amounts)
    variance = sum((x - mean_val) ** 2 for x in amounts) / len(amounts)
    std_dev = math.sqrt(variance)
    if std_dev == 0:
        return []

    anomalies = []
    for e in expenses:
        z_score = (e["amount"] - mean_val) / std_dev
        if z_score >= z_threshold:
            anomalies.append((e, round(z_score, 2)))
    return anomalies


def forecast_monthly_spend(expenses):
    """Estimate 30-day spending pace based on unique active dates in expenses."""
    if not expenses:
        return 0.0
    dates = sorted({datetime.strptime(e["date"], "%Y-%m-%d") for e in expenses})
    span_days = max(1, (dates[-1] - dates[0]).days + 1)
    total = sum(e["amount"] for e in expenses)
    daily_rate = total / span_days
    return round(daily_rate * 30, 2)


def generate_local_ai_insights(expenses):
    """Produce actionable local AI-style coaching insights from expense history."""
    summary = compute_summary(expenses)
    if summary["count"] == 0:
        return ["No expenses recorded yet. Add a few expenses to unlock AI insights!"]

    insights = []
    top_cat, top_amt = next(iter(summary["by_category"].items()))
    top_pct = (top_amt / summary["total"]) * 100
    insights.append(
        f"Top Spending Category: {top_cat} accounts for {top_pct:.1f}% ({top_amt:.2f}) of your total spend."
    )

    if top_pct >= 45:
        suggested_cap = round(top_amt * 0.85, 2)
        insights.append(
            f"Optimization Tip: Trimming {top_cat} by 15% (target <= {suggested_cap:.2f}) "
            f"would save {top_amt - suggested_cap:.2f}."
        )

    projected = forecast_monthly_spend(expenses)
    insights.append(f"30-Day Spend Forecast (at current pace): {projected:.2f}")

    anomalies = detect_anomalies(expenses)
    if anomalies:
        flagged = ", ".join(f"#{e['id']} ({e['description']}: {e['amount']:.2f}, z={z})" for e, z in anomalies)
        insights.append(f"Unusual Spend Alert(s): {flagged}")
    else:
        insights.append("Consistency Check: Spending looks steady with no major outlier spikes.")

    return insights


def fetch_gemini_advice(expenses, api_key=None):
    """
    Optional live LLM coaching via Google Gemini REST API (stdlib urllib only).
    Requires GEMINI_API_KEY in environment or passed explicitly.
    """
    key = api_key or os.environ.get("GEMINI_API_KEY")
    if not key:
        return None

    summary = compute_summary(expenses)
    prompt = (
        "You are a concise personal finance coach for a university student. "
        f"Analyze this spending summary and give 3 crisp, actionable bullet tips: {json.dumps(summary)}"
    )
    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={key}"
    payload = json.dumps({"contents": [{"parts": [{"text": prompt}]}]}).encode("utf-8")
    req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"}, method="POST")

    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            body = json.loads(resp.read().decode("utf-8"))
            return body["candidates"][0]["content"]["parts"][0]["text"].strip()
    except (urllib.error.URLError, KeyError, IndexError, TimeoutError):
        return None


def export_to_csv(expenses, csv_filepath="expenses_export.csv"):
    path = Path(csv_filepath)
    fieldnames = ["id", "date", "category", "amount", "description"]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(expenses)
    return path


def display_expenses(expenses):
    if not expenses:
        print("\nNo expenses recorded yet.")
        return

    header = f"{'ID':<4} {'Date':<12} {'Category':<15} {'Amount':>10}  {'Description'}"
    print("\n" + header)
    print("-" * (len(header) + 15))
    for e in expenses:
        print(
            f"{e['id']:<4} {e['date']:<12} {e['category']:<15} "
            f"{e['amount']:>10.2f}  {e['description']}"
        )


def display_summary(expenses):
    summary = compute_summary(expenses)
    if summary["count"] == 0:
        print("\nNo expenses to summarize.")
        return

    print("\n=== Spending Summary ===")
    print(f"Total Entries   : {summary['count']}")
    print(f"Total Spent     : {summary['total']:.2f}")
    print(f"Average Expense : {summary['average']:.2f}")
    highest = summary["highest"]
    print(f"Highest Expense : {highest['amount']:.2f} ({highest['category']} - {highest['description']})")
    print("\nBreakdown by Category:")
    for cat, amt in summary["by_category"].items():
        pct = (amt / summary["total"]) * 100
        print(f"  - {cat:<15}: {amt:>10.2f} ({pct:5.1f}%)")


def build_categorizer(expenses):
    categorizer = ExpenseCategorizer(SEED_TRAINING_DATA)
    for e in expenses:
        categorizer.train_one(e["description"], e["category"])
    return categorizer


def main(filepath=DEFAULT_DATA_FILE):
    expenses = load_expenses(filepath)
    categorizer = build_categorizer(expenses)

    print("==================================================")
    print("  AI-Powered Personal Expense Tracker v2.0 (M05)  ")
    print("==================================================")

    while True:
        print("\nMenu:")
        print("  1. AI Quick-Add (Natural Language + Auto-Categorize)")
        print("  2. Manual Add Expense (with AI Category Suggestion)")
        print("  3. View All Expenses")
        print("  4. Filter by Category")
        print("  5. Spending Summary")
        print("  6. AI Insights, Anomalies & Budget Coach")
        print("  7. Delete Expense")
        print("  8. Export to CSV")
        print("  9. Exit")

        choice = input("Choose an option (1-9): ").strip()

        if choice == "1":
            sentence = input("Describe expense (e.g., 'Spent 320 on Uber to station yesterday'): ")
            try:
                parsed = parse_natural_language_expense(sentence, categorizer)
            except ValueError as err:
                print(f"Parse Error: {err}")
                continue

            print(
                f"AI Parsed -> Amount: {parsed['amount']:.2f} | Date: {parsed['date']} | "
                f"Desc: '{parsed['description']}' | Predicted Category: {parsed['category']} "
                f"({parsed['confidence'] * 100:.1f}% confidence)"
            )
            override = input("Press Enter to accept category or type override: ").strip()
            final_cat = override if override else parsed["category"]
            entry = add_expense(expenses, parsed["amount"], final_cat, parsed["description"], parsed["date"])
            categorizer.train_one(entry["description"], entry["category"])
            save_expenses(expenses, filepath)
            print(f"Saved expense #{entry['id']} under '{entry['category']}'.")

        elif choice == "2":
            try:
                amount = float(input("Enter amount: ").strip())
            except ValueError:
                print("Invalid amount.")
                continue
            description = input("Enter description: ").strip()
            suggested_cat, conf = categorizer.predict(description)
            print(f"AI Suggested Category: {suggested_cat} ({conf * 100:.1f}% confidence)")
            category = input(f"Enter category (Enter for {suggested_cat}): ").strip() or suggested_cat
            date_input = input("Enter date YYYY-MM-DD (blank for today): ").strip() or None
            try:
                entry = add_expense(expenses, amount, category, description, date_input)
                categorizer.train_one(entry["description"], entry["category"])
                save_expenses(expenses, filepath)
                print(f"Added expense #{entry['id']}: {entry['category']} - {entry['amount']:.2f}")
            except ValueError as err:
                print(f"Error: {err}")

        elif choice == "3":
            display_expenses(expenses)
        elif choice == "4":
            cat = input("Enter category to filter: ").strip()
            display_expenses(filter_by_category(expenses, cat))
        elif choice == "5":
            display_summary(expenses)
        elif choice == "6":
            print("\n=== AI Financial Coach & Anomaly Report ===")
            for tip in generate_local_ai_insights(expenses):
                print(f"  * {tip}")
            llm_advice = fetch_gemini_advice(expenses)
            if llm_advice:
                print("\n=== Live Gemini LLM Advice ===")
                print(llm_advice)
            else:
                print("\n(Tip: Set GEMINI_API_KEY in your environment to enable live Gemini LLM coaching.)")
        elif choice == "7":
            try:
                exp_id = int(input("Enter Expense ID to delete: ").strip())
            except ValueError:
                print("Please enter a valid numeric ID.")
                continue
            if delete_expense(expenses, exp_id):
                save_expenses(expenses, filepath)
                print(f"Deleted expense #{exp_id}.")
            else:
                print(f"Expense #{exp_id} not found.")
        elif choice == "8":
            out_name = input("Enter CSV filename (default: expenses_export.csv): ").strip() or "expenses_export.csv"
            out_path = export_to_csv(expenses, out_name)
            print(f"Exported {len(expenses)} expenses to {out_path}")
        elif choice == "9":
            print("Goodbye!")
            break
        else:
            print("Invalid option. Please select 1 to 9.")


if __name__ == "__main__":
    main()
