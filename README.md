# Module 05: AI Tools & Mini Project — AI-Powered Personal Expense Tracker (v2.0)

An AI-upgraded evolution of my **Module 02 Personal Expense Tracker**, built for **Module 05: AI Tools & Mini Project** (`10/11/2026 – 13/11/2026`).

## Objectives Covered
1. **Explored AI Tools:** Benchmarked ChatGPT, Google Gemini, and Microsoft Copilot (documented in `AI_TOOLS_EXPLORATION.md`).
2. **AI-Assisted Workflows:** Applied AI tools for architecture design, regex/NLP debugging, unit-test generation, and documentation.
3. **AI-Powered Project Upgrade:** Enhanced the Module 02 CLI Expense Tracker into **v2.0** with machine learning, NLP parsing, anomaly detection, spend forecasting, and optional Gemini LLM coaching.
4. **LinkedIn Learning Journey Post:** Ready-to-share milestone reflections included in the deliverables bundle.

## What's New in v2.0 (AI Upgrades)
* **Natural Language Quick-Add:** Type `"Spent Rs 340 on Uber cab ride yesterday"` — automatically extracts amount, date, clean description, and predicted category.
* **Built-In ML Auto-Categorizer:** Multinomial Naive Bayes text classifier (pure Python, zero `pip install`) with Laplace smoothing, confidence scores, and **online learning** from every saved expense.
* **Anomaly Detection:** Flags unusual high-value spending spikes via Z-score analysis.
* **Monthly Spend Forecasting & Local AI Coach:** Projects 30-day spending pace and recommends category caps.
* **Optional Live Gemini API Coaching:** Automatically connects to Google's `gemini-2.5-flash` REST API if `GEMINI_API_KEY` is set in your environment.

## Repository Structure
```text
module-05-ai-expense-tracker/
├── README.md
├── AI_TOOLS_EXPLORATION.md
├── .gitignore
├── ai_expense_tracker.py
└── test_ai_expense_tracker.py
```

## How to Run
Requires Python 3.8+ (zero external dependencies):

```bash
python ai_expense_tracker.py
```

### Enable Optional Live Gemini Coaching (PowerShell)
```powershell
$env:GEMINI_API_KEY="your-api-key-here"
python ai_expense_tracker.py
```

## Run Unit Tests
```bash
python -m unittest test_ai_expense_tracker.py -v
```
