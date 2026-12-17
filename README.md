# Airtel Care and Retention Capstone

An end-to-end data science capstone project focused on customer churn analysis, customer-care operations, and a grounded AI-powered care assistant.

The project simulates the work of Airtel's customer-experience analytics team. Its objective is to transform raw subscriber, usage, and support-ticket data into reliable analytical outputs, build and evaluate a churn prediction model, and develop an AI assistant that can answer customer questions using a controlled knowledge base.

All datasets and help-centre articles used in this project are synthetic. No real Airtel customer records or confidential company information are used.

---

## Project Objectives

The project addresses four key business questions:

1. **Data reliability:** Can the incoming subscriber and support-ticket data be trusted, and how should it be ingested, validated, and cleaned?
2. **Care-service performance:** What do relational database queries and statistical analysis reveal about customer support and service performance?
3. **Customer churn:** Which subscribers are likely to leave, and how can the retention team prioritize outreach?
4. **Grounded AI assistance:** Can an AI assistant answer questions using approved policy information, refuse unsupported requests, and help prioritize customer-care work?

The project is divided into five parts:

| Part | Area | Main objective |
|---|---|---|
| A | Ingest, Validate and Clean | Build reliable datasets from raw data and measure data-quality issues. |
| B | Relational Layer and SQL | Create a constrained SQLite database, answer business questions, and generate subscriber features. |
| C | Statistical Evidence | Analyze support performance using descriptive statistics, sampling, hypothesis testing, confidence intervals, and visualizations. |
| D | Churn Model | Train and evaluate churn prediction models, check for leakage, and select an outreach threshold based on cost. |
| E | Grounded Care Assistant | Build a validated, retrieval-based assistant with safety guardrails and a customer-priority queue. |

## Technology Stack

The project uses Python and data-science libraries for data processing, analysis, and machine learning.

- **Python:** Main programming language.
- **Pandas and NumPy:** Data manipulation and numerical calculations.
- **SQLite:** Relational database.
- **SQL:** Database queries and feature extraction.
- **DuckDB:** Analytical query engine comparison.
- **SciPy:** Statistical testing.
- **Scikit-learn:** Machine learning.
- **Matplotlib and Seaborn:** Data visualization.
- **Streamlit:** Customer-care application.
- **Pytest:** Automated testing.

The exact package versions used are pinned in `requirements.txt`.

---

# Part A — Ingest, Validate and Clean

## Objective

Part A establishes the data foundation for the entire project. It handles paginated support-ticket ingestion, audits the raw subscriber data, validates records against a schema, cleans inconsistent values, handles duplicates and missing values, and produces reproducible clean datasets.

### 1. Ticket ingestion

The support tickets are fetched through a simulated paginated API.

The ingestion process handles:

- Bearer-token authentication.
- Pagination until an empty page is returned.
- HTTP 429 rate limiting using the `Retry-After` header.
- Timeout handling and exponential backoff.
- Authentication failures without unnecessary retries.
- Duplicate ticket removal using `ticket_id`.
- Ingestion statistics and reporting.

**Ingestion results:**

| Metric | Result |
|---|---:|
| Raw ticket rows fetched | 3,594 |
| Unique tickets | 3,582 |
| Duplicate tickets removed | 12 |
| API calls | 83 |
| Pages containing data | 72 |
| HTTP 429 responses | 9 |
| Timeouts | 1 |
| Simulated wait time | 19 seconds |
| Authentication failure status | 401 |
| Authentication failure retried | No |

The results are saved in `outputs/ingest_report.json`.

### 2. Subscriber data audit

The raw subscriber dataset is audited before cleaning to identify data-quality issues.

The audit checks for:

- Exact duplicate records.
- Duplicate subscriber IDs.
- Missing values.
- Invalid tenure and monthly charges.
- Inconsistent billing totals.
- Unparseable signup dates.
- Unknown plan IDs.
- Inconsistent raw contract and city values.

**Key audit findings:**

| Audit check | Findings |
|---|---:|
| Raw subscriber rows | 2,450 |
| Exact duplicate rows | 30 |
| Duplicate subscriber IDs after exact duplicates | 20 |
| Missing tenure values | 90 |
| Missing monthly charges | 60 |
| Missing support calls | 25 |
| Missing plan IDs | 5 |
| Invalid tenure values | 6 |
| Non-positive monthly charges | 8 |
| Billing-total mismatches | 90 |
| Unparseable signup dates | 18 |
| Unknown plan IDs | 7 |

The complete audit is saved in `outputs/audit_report.csv`.

### 3. Schema validation

A validation schema is implemented in `schema_check.py`.

It checks required fields, data types, allowed values, and numeric ranges.

Validation is performed on both raw and cleaned subscriber records. The cleaned records must pass validation without field-rule violations.

Results are saved in `outputs/validation_report.csv`.

### 4. Data cleaning

The cleaning process includes:

- Trimming whitespace and standardizing text.
- Normalizing names, phone numbers, contract types, and cities.
- Removing exact duplicates.
- Resolving duplicate subscriber IDs using the latest `last_updated` value.
- Rejecting subscribers with missing or unknown plan IDs.
- Converting numeric columns and handling invalid values.
- Imputing missing tenure, support-call, and monthly-charge values.
- Parsing signup dates.
- Flagging billing mismatches and invalid signup dates.
- Removing tickets and usage records belonging to rejected subscribers.
- Sorting the cleaned datasets and checking repeatability using SHA-256 hashes.

Monthly charges are imputed using the median of the corresponding plan rather than a global statistic.

### 5. Part A output summary

| Output | Result |
|---|---:|
| Clean subscribers | 2,388 |
| Clean tickets | 3,568 |
| Clean monthly usage records | 14,328 |
| Rejected subscriber records | 12 |
| Rejected ticket records | 14 |
| Rejected monthly usage records | 72 |
| Tenure values imputed | 96 |
| Monthly charges imputed | 68 |
| Support-call values imputed | 25 |
| Billing mismatches flagged | 70 |
| Invalid signup dates flagged | 18 |

The cleaning process also verifies that the two full cleaning runs produce matching SHA-256 hashes.

### 6. Imputation trade-off (A-2)

Three imputation strategies are compared using mean absolute error (MAE):

| Strategy | Reference MAE (INR) |
|---|---:|
| Global mean | 194.38 |
| Global median | 187.15 |
| Median within plan | 50.25 |

The plan-wise median is selected because it has substantially lower prediction error than either global method.

Using a global median instead would increase the MAE by approximately INR 136.90 per subscriber, while using the global mean would increase it by approximately INR 144.13 per subscriber.

A global method may be more appropriate if the dataset contains very few records per plan or if plan-level groups are not sufficiently representative. However, where plans have different pricing structures, plan-wise imputation better preserves those differences.

*The MAE figures above should be checked against the generated `outputs/imputation_experiment.csv` before final submission.*

### 7. Part A files and outputs

Main implementation files:

- `part_a_ingest.py`
- `schema_check.py`
- `part_a_clean.py`

Important generated outputs:

- `outputs/ingest_report.json`
- `outputs/audit_report.csv`
- `outputs/validation_report.csv`
- `outputs/rejected_rows.csv`
- `outputs/clean_log.json`
- `outputs/imputation_experiment.csv`

Clean datasets:

- `data/clean/subscribers.csv`
- `data/clean/tickets.csv`
- `data/clean/monthly_usage.csv`

---

# Part B — Relational Layer and SQL Answers

## Objective

Part B converts the cleaned Part A datasets into a relational database, enforces database constraints, answers nine business questions using SQL, compares SQL results with pandas and DuckDB, and creates the subscriber feature table required by Part D.

### 1. Database design

The main database is SQLite, stored at:

`data/care.db`

Five relational tables are created:

| Table | Purpose |
|---|---|
| `plans` | Stores plan information. |
| `subscribers` | Stores subscriber details and churn-related fields. |
| `agents` | Stores customer-care agent information. |
| `tickets` | Stores support-ticket information. |
| `monthly_usage` | Stores monthly subscriber data usage. |

The database schema implements:

- Primary keys on all tables.
- A composite primary key on `(subscriber_id, month)` in `monthly_usage`.
- Foreign-key relationships between the tables.
- NOT NULL constraints.
- UNIQUE constraints on subscriber phone numbers and plan names.
- DEFAULT values for country and support-call counts.
- Foreign-key enforcement through `PRAGMA foreign_keys = ON`.

The Part A bookkeeping columns are excluded from the database.

### 2. Database loading and constraint testing

The clean CSV files are loaded into SQLite.

The database loading process checks the expected row counts and attempts five invalid inserts to verify that the constraints work correctly.

**Database row counts:**

| Table | Rows |
|---|---:|
| plans | 8 |
| subscribers | 2,388 |
| agents | 30 |
| tickets | 3,568 |
| monthly_usage | 14,328 |

**Constraint tests:**

| Test | Expected result | Purpose |
|---|---|---|
| `fk_unknown_plan` | Rejected | Prevents subscribers from referencing nonexistent plans. |
| `pk_duplicate` | Rejected | Prevents duplicate subscriber IDs. |
| `unique_phone` | Rejected | Prevents multiple subscribers from sharing the same phone number. |
| `not_null_name` | Rejected | Prevents subscribers from being stored without a name. |
| `fk_unknown_subscriber` | Rejected | Prevents tickets from referencing nonexistent subscribers. |
| `defaults` | Accepted | Confirms the default country and support-call values. |

All five invalid inserts raise `sqlite3.IntegrityError`. Test inserts are rolled back so the original database row counts remain unchanged.

Results are saved in:

- `outputs/db_counts.csv`
- `outputs/constraint_tests.csv`

### 3. SQL business analysis

Nine named SQL queries are implemented in `queries.sql`.

| Query | Analysis | SQL techniques |
|---|---|---|
| q01_filter | Filters subscribers in Delhi and Pune based on charges and names. | IN, BETWEEN, LIKE, ORDER BY, LIMIT, OFFSET |
| q02_plan_summary | Calculates subscriber counts, average charges, and churn rates by plan. | INNER JOIN, GROUP BY, COUNT, AVG, SUM |
| q03_plan_leftjoin | Includes all plans, even plans without subscribers. | LEFT JOIN, COUNT |
| q04_idle_agents | Identifies agents who have not handled any tickets. | LEFT JOIN, IS NULL |
| q05_set_operations | Compares subscribers with billing and router tickets. | UNION ALL, UNION, INTERSECT, EXCEPT |
| q06_slow_billing_subscribers | Finds the five subscribers with the highest average closed billing-ticket resolution times above the overall average. | CTEs, AVG, subquery |
| q07_top_per_city | Ranks the three highest-charging subscribers in each city. | ROW_NUMBER, RANK, DENSE_RANK, window functions |
| q08_usage_trend | Calculates October and September usage, percentage change, and three-month moving average. | LAG, AVG, window functions |
| q09_features | Creates the final subscriber-level feature table. | CTEs, INNER JOIN, LEFT JOIN, window functions |

The queries are executed using `run_queries.py`, with individual results saved as CSV files under `outputs/`.

### 4. SQL result validation

The results of five SQL queries are independently recomputed using pandas:

- q02_plan_summary
- q03_plan_leftjoin
- q05_set_operations
- q07_top_per_city
- q08_usage_trend

The q07 ranking query is also recomputed using DuckDB.

The comparison checks row counts and numerical values, allowing a tolerance of 0.01 plus floating-point error.

**Reconciliation results:**

| Query | Comparison engine | SQL rows | Other rows | Match |
|---|---|---:|---:|---|
| q02_plan_summary | pandas | 7 | 7 | True |
| q03_plan_leftjoin | pandas | 8 | 8 | True |
| q05_set_operations | pandas | 1 | 1 | True |
| q07_top_per_city | pandas | 24 | 24 | True |
| q08_usage_trend | pandas | 2,388 | 2,388 | True |
| q07_top_per_city | DuckDB | 24 | 24 | True |

All six comparisons match.

The q01 filter is also run without LIMIT and OFFSET. It returns 31 rows, recorded in `outputs/q01_unpaged_rows.txt`.

### 5. SQL engine performance comparison (B-1)

SQLite, pandas, and DuckDB are compared using measured execution times for q07 and q08.

**Actual measurements from this project:**

| Engine | Query | Execution time (seconds) |
|---|---|---:|
| SQLite | q07 | 0.0142 |
| SQLite | q08 | 0.0636 |
| pandas | q07 | 0.0088 |
| pandas | q08 | 0.5394 |
| DuckDB | q07 | 0.0165 |
| DuckDB | q08 | 0.0214 |

For q07, pandas was the fastest in this experiment. For q08, SQLite was fastest, followed by DuckDB, while pandas took longer.

For a nightly analytical workload involving 100 million rows, DuckDB would be a reasonable choice because it is designed for analytical workloads and performed well on the usage-trend query. However, these measurements come from a much smaller dataset and should not be treated as proof of performance at 100 million rows. A representative large-scale benchmark would be needed before making a production decision.

The comparison is saved in `outputs/engine_comparison.csv`.

### 6. UNION versus UNION ALL

The q05 query compares subscribers with billing and router tickets using SQL set operations.

| Operation | Result |
|---|---:|
| UNION ALL | 1,501 |
| UNION | 1,261 |
| INTERSECT | 240 |
| Billing only | 642 |

`UNION ALL` retains duplicate records, whereas `UNION` removes duplicates.

The difference between the two results is 240, which represents subscribers appearing in both sets.

- `UNION` is appropriate when a distinct combined list is required.
- `UNION ALL` is appropriate when duplicate rows must be retained or when combining records without the additional deduplication step.

### 7. Subscriber feature table

The q09 query produces one row per subscriber and combines subscriber information, plan details, support-ticket metrics, and monthly usage metrics.

The final feature table contains 15 columns:

1. subscriber_id
2. line
3. contract
4. tenure_months
5. monthly_charges_inr
6. support_calls_30d
7. autopay
8. tickets_90d
9. avg_resolution_hours
10. high_priority_tickets
11. usage_change_pct
12. usage_3m_avg_gb
13. cancellation_reason
14. retention_offer_declined
15. churned

The table contains 2,388 subscribers and is sorted by `subscriber_id`.

The required usage and resolution columns are rounded to two decimal places. Ticket metrics remain NULL for subscribers without matching tickets, as required by the assignment.

The final dataset is saved as:

`outputs/subscriber_features.csv`

This file is the input feature dataset for Part D.

### 8. Part B files and outputs

Main implementation files:

- `schema.sql`
- `build_db.py`
- `queries.sql`
- `run_queries.py`
- `part_b_reconcile.py`

Important generated outputs:

- `outputs/db_counts.csv`
- `outputs/constraint_tests.csv`
- `outputs/sql_q01_filter.csv` through `outputs/sql_q09_features.csv`
- `outputs/q01_unpaged_rows.txt`
- `outputs/sql_pandas_reconciliation.csv`
- `outputs/engine_comparison.csv`
- `outputs/subscriber_features.csv`

The SQLite database `data/care.db` is generated by `build_db.py` and is excluded from version control.

---

# Trade-off Ledger

| Part | Decision | Alternative considered | Reason and cost |
|---|---|---|---|
| A | Use the median monthly charge within each plan. | Global mean and global median. | Plan-level median produced a much lower MAE in the imputation experiment. It requires sufficient observations within each plan. |
| B | Use SQLite as the main relational database. | pandas and DuckDB for the main database layer. | SQLite provides the required relational constraints and persistent database. Analytical engines are useful for independent result comparisons and performance experiments. |
| B | Use DuckDB as a candidate for large analytical workloads. | SQLite and pandas. | DuckDB performed well on q08, but the measured dataset is small and a large-scale benchmark is still necessary. |
| B | Use UNION when distinct subscriber IDs are needed. | UNION ALL. | UNION removes duplicates, while UNION ALL retains them. The appropriate choice depends on whether duplicate records are meaningful. |

---

# How to Run

Run commands from the repository root.

## Environment setup

Use Python 3.12 or newer.

Create and activate a virtual environment:

```bash
python -m venv venv
```

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

Install the pinned dependencies:

```bash
pip install -r requirements.txt
```

## Part A — Data generation, ingestion and cleaning

Generate the synthetic source data once:

```bash
python generate_data.py
```

Fetch support tickets and generate the ingestion report:

```bash
python part_a_ingest.py
```

Audit, validate, clean, and generate the Part A outputs:

```bash
python part_a_clean.py
```

## Part B — Database, SQL and reconciliation

Build the SQLite database, load the clean data, and run constraint tests:

```bash
python build_db.py
```

Execute the nine SQL queries:

```bash
python run_queries.py
```

Reconcile SQL results with pandas and DuckDB, benchmark the engines, and generate the subscriber feature table:

```bash
python part_b_reconcile.py
```
