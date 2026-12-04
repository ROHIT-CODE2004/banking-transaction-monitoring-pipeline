"""Step 2 - Clean: standardise values, fix types and reject unusable records.

Nothing is silently dropped: every removed row is returned with a reason.
"""
import numpy as np
import pandas as pd

CITY_ALIASES = {"bombay": "Mumbai", "bangalore": "Bengaluru", "madras": "Chennai",
                "calcutta": "Kolkata", "new delhi": "Delhi"}
TYPE_MAP = {"DEBIT": "DEBIT", "DR": "DEBIT", "D": "DEBIT",
            "CREDIT": "CREDIT", "CR": "CREDIT", "C": "CREDIT"}
CHANNEL_MAP = {"UPI": "UPI", "POS": "POS", "ATM": "ATM", "NETBANKING": "NETBANKING",
               "NET BANKING": "NETBANKING", "BRANCH": "BRANCH"}
STATUS_MAP = {"SUCCESS": "SUCCESS", "SUCCESSFUL": "SUCCESS", "FAILED": "FAILED", "FAILURE": "FAILED"}
NULL_WORDS = ["", "na", "n/a", "null", "none", "nan", "-"]


def _strip_text(df):
    """Trim spaces and turn words such as 'N/A' into empty strings."""
    out = df.copy()
    for column in out.columns:
        text = out[column].fillna("").astype(str).str.strip()
        out[column] = text.mask(text.str.lower().isin(NULL_WORDS), "")
    return out


def standardise_city(series):
    lowered = series.str.lower()
    return lowered.map(CITY_ALIASES).fillna(series.str.title()).replace("", "Unknown")


def parse_amount(series):
    """Accept '1,200.50', '₹1200', 'INR 1200' or 'Rs. 1200'. Anything else becomes NaN."""
    text = series.str.replace(r"(?i)^\s*(₹|inr|rs\.?)\s*|,", "", regex=True)
    return pd.to_numeric(text, errors="coerce")


def parse_timestamp(series):
    """Try each known format explicitly, so day and month are never guessed."""
    parsed = pd.to_datetime(series, format="%Y-%m-%d %H:%M:%S", errors="coerce")
    for fmt in ["%d/%m/%Y %H:%M:%S", "%d/%m/%Y %H:%M", "%Y-%m-%dT%H:%M:%S"]:
        parsed = parsed.fillna(pd.to_datetime(series, format=fmt, errors="coerce"))
    return parsed


def clean_transactions(raw, valid_accounts, file_date, max_amount):
    """Return (clean rows, rejected rows, quality counts) for one daily file."""
    df = _strip_text(raw)
    stats = {"rows_received": len(df)}

    amount = parse_amount(df["amount"])
    timestamp = parse_timestamp(df["timestamp"])
    txn_type = df["transaction_type"].str.upper().map(TYPE_MAP)
    status = df["status"].str.upper().map(STATUS_MAP)
    channel = df["channel"].str.upper().map(CHANNEL_MAP).fillna("UNKNOWN")
    city = standardise_city(df["city"])
    category = df["merchant_category"].str.title().replace("", "Unknown")
    account = df["account_id"].str.upper()

    # Count what is repaired, so data quality can be tracked over time.
    plain_amount = pd.to_numeric(df["amount"], errors="coerce")
    standard_time = pd.to_datetime(df["timestamp"], format="%Y-%m-%d %H:%M:%S", errors="coerce")
    stats["fixed_amount_format"] = int((amount.notna() & plain_amount.isna()).sum())
    stats["fixed_date_format"] = int((timestamp.notna() & standard_time.isna()).sum())
    stats["fixed_labels"] = int((
        ((channel != df["channel"]) & (df["channel"] != ""))
        | (txn_type.notna() & (txn_type != df["transaction_type"]))
        | ((city != df["city"]) & (df["city"] != ""))).sum())
    stats["filled_missing"] = int(
        (df[["channel", "city", "merchant_category"]] == "").to_numpy().sum())

    # The first failing check decides the rejection reason.
    exact_copy = df.duplicated(keep="first")
    checks = [
        (exact_copy, "exact duplicate"),
        (df["transaction_id"] == "", "missing transaction_id"),
        (account == "", "missing account_id"),
        (~account.isin(valid_accounts), "unknown account_id"),
        (timestamp.isna(), "invalid timestamp"),
        (timestamp.notna() & (timestamp.dt.date != file_date), "timestamp outside file date"),
        (amount.isna() | ~np.isfinite(amount), "missing or non-numeric amount"),
        (amount <= 0, "amount not positive"),
        (amount > max_amount, "amount above allowed maximum"),
        (txn_type.isna(), "invalid transaction_type"),
        (status.isna(), "invalid status"),
    ]
    reason = pd.Series(np.select([c.to_numpy(bool) for c, _ in checks],
                                 [text for _, text in checks], default=""), index=df.index)
    # Duplicate IDs are checked among valid rows only, so a good copy survives a broken one.
    valid = reason == ""
    repeated = df.loc[valid, "transaction_id"].duplicated(keep="first")
    reason.loc[repeated[repeated].index] = "duplicate transaction_id"

    clean = df.assign(account_id=account, timestamp=timestamp, amount=amount.round(2),
                      transaction_type=txn_type, channel=channel, merchant_category=category,
                      city=city, status=status)
    clean = clean[reason == ""].reset_index(drop=True)
    rejected = raw[reason != ""].assign(reject_reason=reason[reason != ""]).reset_index(drop=True)

    stats["rows_clean"] = len(clean)
    stats["rows_rejected"] = len(rejected)
    stats["duplicates_removed"] = int(rejected["reject_reason"].str.contains("duplicate").sum())
    if len(clean) + len(rejected) != len(raw):
        raise RuntimeError("Row count check failed during cleaning")
    return clean, rejected, stats


def clean_customers(raw):
    df = _strip_text(raw).drop_duplicates()
    df = df[df["customer_id"] != ""].drop_duplicates("customer_id").copy()
    age = pd.to_numeric(df["age"], errors="coerce")
    age = age.where(age.between(18, 110))
    df["age_was_missing"] = age.isna()
    df["age"] = age.fillna(age.median() if age.notna().any() else 0).astype(int)
    df["home_city"] = standardise_city(df["home_city"])
    df["segment"] = df["segment"].str.title().replace("", "Unknown")
    return df.reset_index(drop=True)


def clean_accounts(raw, customer_ids):
    df = _strip_text(raw).drop_duplicates()
    df["account_id"] = df["account_id"].str.upper()
    df = df[(df["account_id"] != "") & df["customer_id"].isin(customer_ids)]
    df = df.drop_duplicates("account_id").copy()
    df["branch"] = df["branch"].replace("", "Unknown")
    df["account_type"] = df["account_type"].str.title().replace("", "Unknown")
    return df.reset_index(drop=True)
