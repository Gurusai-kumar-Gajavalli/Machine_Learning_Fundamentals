# AI Tools Exploration: Coding, Research & Productivity (Module 05)

**Timeline:** 10/11/2026 – 13/11/2026

## 1. Comparing Major AI Assistants

| Tool | Best Strengths | Ideal Everyday Workflows |
| :--- | :--- | :--- |
| **ChatGPT (OpenAI)** | Versatile reasoning, rapid prototyping, code refactoring, structured brainstorming | Drafting algorithms, generating unit tests, explaining error tracebacks, structuring docs |
| **Google Gemini** | Large context window, strong multimodal & coding workflows, Google Workspace/Colab integration | Exploring notebooks in Colab, synthesizing long research docs, generating clean Python/ML pipelines |
| **Microsoft Copilot** | Deep integration into VS Code / GitHub (inline autocomplete) & Microsoft 365 (Word, Excel, PowerPoint) | Line-by-line IDE code completion, summarizing meetings/docs, spreadsheet formulas |

---

## 2. How AI Tools Assisted Across Coding, Research & Productivity

### Coding & Debugging
* **Architecture Upgrade:** Used AI brainstorming to plan the v2.0 upgrade of the Module 02 Expense Tracker—moving from manual category entry to a self-contained **Multinomial Naive Bayes auto-categorizer** and **regex NLP parser**.
* **Automated Unit Testing:** Generated edge-case test scenarios (yesterday date parsing, anomaly Z-scores, online classifier updates) to validate reliability.
* **Zero-Dependency Design:** Iterated with AI to keep the entire application standard-library-only (`re`, `math`, `json`, `csv`, `urllib`) while offering optional live **Gemini API** integration.

### Research & Concept Mastery
* Compared classical lightweight text classification (**Naive Bayes with Laplace smoothing**) vs. heavy deep-learning models for small personal datasets—confirming Naive Bayes trains instantaneously and adapts online after every single user correction.
* Researched Z-score outlier thresholds for flagging abnormal transactions in small personal expense histories.

### Productivity & Prompting Patterns Used
1. **Role + Constraints Prompting:** *"Act as a senior Python engineer. Write a Multinomial Naive Bayes classifier using only Python's standard library with Laplace smoothing and confidence scores."*
2. **Test-First Prompting:** *"Generate `unittest` cases covering malformed inputs, currency symbols (`Rs`, `$`), and relative dates (`yesterday`, `today`)."*
3. **Iterative Review Prompting:** *"Audit this function for edge cases when fewer than 3 expenses exist or standard deviation is zero."*
