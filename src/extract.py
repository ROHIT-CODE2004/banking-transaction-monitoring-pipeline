"""Step 1 - Extract: find input files, load them and check their structure."""
import re
from datetime import date

from src.utils import read_text_csv

REQUIRED = {
    "transactions": ["transaction_id", "account_id", "timestamp", "amount", "transaction_type",
                     "channel", "merchant_category", "city", "status"],
    "customers": ["customer_id", "age", "home_city", "segment"],
    "accounts": ["account_id", "customer_id", "branch", "account_type"],
}
FILE_PATTERN = re.compile(r"^transactions_(\d{4}-\d{2}-\d{2})\.csv$")


def find_daily_files(raw_dir):
    """Return {date: path} for every daily transaction file, oldest first."""
    found = {}
    for path in raw_dir.glob("transactions_*.csv"):
        match = FILE_PATTERN.match(path.name)
        if match:
            found[date.fromisoformat(match.group(1))] = path
    return dict(sorted(found.items()))


def extract(path, kind):
    """Load one CSV as text. Fail early if the file or a column is missing."""
    if not path.exists():
        raise FileNotFoundError(f"Missing input file: {path}")
    df = read_text_csv(path)
    df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")
    missing = [c for c in REQUIRED[kind] if c not in df.columns]
    if missing:
        raise ValueError(f"{path.name} is missing columns: {missing}")
    if df.empty:
        raise ValueError(f"{path.name} has no rows")
    return df[REQUIRED[kind]]
