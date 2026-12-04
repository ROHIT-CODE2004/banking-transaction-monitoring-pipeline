# Automated Banking Transaction Monitoring Pipeline

An end-to-end Python pipeline that takes messy daily transaction files, cleans them,
builds customer behaviour features, flags suspicious transactions **with a reason**,
and publishes CSV reports for Power BI or Tableau. It runs with one command and on a schedule.

> All data is **synthetic**. No real customer information is used.

## Results (70 days of generated data)

| Measure | Result |
|---|---|
| Raw rows processed | 215,004 |
| Rejected, with a recorded reason | 5,670 (including 3,150 duplicates) |
| Run time for all 70 days | about 25 seconds on the development machine |
| Precision (flags that were planted fraud) | 72.3% |
| Fraud incidents caught | 630 of 756 (83.3%) |
| Fraud transactions caught | 48.6% |

Measured on 63 days (the first 7 build up history).

| Planted scenario | Incidents caught |
|---|---|
| Impossible travel | 100% |
| Structuring | 100% |
| Large night debit | 100% |
| Large debit in a new city | 93.7% |
| Velocity (rapid debits) | 79.4% |
| Unusually high amount | 51.3% |

**How to read these numbers:** the fraud was planted by this project's own generator and the
rules were adjusted on the same data, so real-world performance would be different and
probably much lower. Some cases are deliberately subtle (small amounts, short bursts).
Transaction-level recall is low mainly because a burst or structuring rule only fires
once the count threshold is reached, so earlier transactions in the incident are not flagged.

**A tuning decision:** the night and new-city rules first scored 30 points, below the flag
threshold of 50, so they never flagged anything alone. Raising them to 50 improved incident
recall from 60.2% to 83.3% and precision from 68.3% to 72.3%.

## Pipeline

```mermaid
flowchart LR
  A[Daily CSV] --> B[1 Extract] --> C[2 Clean] --> D[3 Transform] --> E[4 Analyze] --> F[5 Load] --> G[Power BI / Tableau]
  C --> R[Rejected records and quality counts]
  H[(Previous 30 days)] --> D
```

| Step | File | What happens |
|---|---|---|
| Extract | `src/extract.py` | Loads files as text and checks required columns |
| Clean | `src/clean.py` | Removes duplicates, repairs formats and labels, validates types, handles missing values |
| Transform | `src/transform.py` | Joins tables, adds calendar fields, customer baselines and time-window features |
| Analyze | `src/analyze.py` | Applies fraud rules, scores risk, builds KPIs |
| Load | `src/load.py` | Writes daily files and dashboard CSVs |
| Automate | `src/pipeline.py`, `main.py` | Runs everything, logs, resumes safely |

## Quick start

Requires Python 3.11 or newer.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m src.generate_data --days 70     # creates sample data ending yesterday
python main.py                            # runs steps 1-5
python -m src.evaluate                    # measures the fraud rules
python main.py --monthly-report YYYY-MM   # readable monthly report
python -m pytest                          # tests
```

## Data cleaning rules

| Problem | Action |
|---|---|
| Exact copy or repeated transaction ID | Keep the first valid one, reject the rest |
| Amount such as `₹1,250.50` | Convert to a number |
| Amount blank, text, zero, negative or too large | Reject |
| Two date formats | Parse each explicitly |
| Bad date, or date not matching the file | Reject |
| Missing or unknown account | Reject |
| `dr`, ` upi `, `Bombay` | Standardise to `DEBIT`, `UPI`, `Mumbai` |
| Missing channel, city or category | Mark as `UNKNOWN` / `Unknown` (never guessed) |
| Invalid customer age | Fill with the median and mark it |

Each day is checked so that **received = clean + rejected**.

## Fraud rules

| Rule | Condition (defaults in `config.yaml`) |
|---|---|
| HIGH_AMOUNT | Debit at least 8x the customer's usual amount and at least 20,000 |
| VELOCITY | 5 or more debits in 10 minutes |
| NIGHT_LARGE | Midnight to 5 am, at least 4x usual and 10,000 |
| NEW_CITY_LARGE | New city, at least 3x usual and 10,000 |
| IMPOSSIBLE_TRAVEL | Card used (POS/ATM) in two cities within 60 minutes |
| STRUCTURING | 3 or more cash deposits of 45,000 to 49,999 in 24 hours |

"Usual" is the median successful debit from earlier days only, with at least 5 past debits.
The impossible-travel rule treats any two cities as too far apart, a simplification.
A flag means "review this", not "this is fraud".

## Efficiency and reliability

- Column operations for features, instead of slow row loops
- Only new or changed days are processed (plus later days, which depend on them)
- Re-running never duplicates results
- A bad file stops the run, is logged, and reports keep their last good version
- Settings live in `config.yaml`

Combined reports are rebuilt from all processed days on each run with new data. For very
large volumes, a database or Parquet files would be the next step.

## Outputs (`data/reports/`)

| File | Use in a dashboard |
|---|---|
| `clean_transactions.csv` | Detailed analysis |
| `flagged_transactions.csv` | Alert list with reasons |
| `daily_summary.csv` | Daily trends |
| `monthly_summary.csv` | Monthly KPIs |
| `branch_summary.csv`, `channel_summary.csv` | Comparisons |
| `customer_risk.csv` | Customers to review |
| `data_quality.csv`, `rejected_records.csv` | Data quality page |

Suggested dashboard pages: Overview, Fraud Alerts, Branches and Channels, Data Quality.

## Automation

**GitHub Actions** (`.github/workflows/pipeline.yml`) runs tests and the pipeline on each push,
daily at 06:00 IST and monthly on the 1st. Download results from the run's *Artifacts*.
Scheduled times can be delayed, and GitHub disables schedules in public repositories after
60 days without activity. The cloud runner starts empty, so this demo regenerates synthetic
data on every run; it does not keep history between runs.

**On your own computer** (files are kept; the computer must be on):

```bash
# Linux / macOS: crontab -e  (daily at 06:00)
0 6 * * * cd /path/to/project && .venv/bin/python main.py
```

On Windows, open Task Scheduler, create a daily task, set the program to
`C:\path\to\project\.venv\Scripts\python.exe`, the argument to `main.py`,
and "Start in" to the project folder.

The scheduled command processes whatever files are in `data/raw/`. A new file must arrive
there each day, named `transactions_YYYY-MM-DD.csv`. For a local demo, run
`python -m src.generate_data --days 70` before `main.py`.

## Possible next steps

- Dashboard screenshots
- Machine learning model (for example Isolation Forest) compared against the rules
- PostgreSQL storage
- Email alerts for high-risk flags
