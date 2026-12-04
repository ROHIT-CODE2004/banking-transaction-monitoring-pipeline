"""Create synthetic banking data with deliberate errors and planted fraud cases.

Usage:  python -m src.generate_data --days 45 --end 2026-11-30
The same date and settings always produce the same file.
"""
import argparse
from datetime import date, timedelta

import numpy as np
import pandas as pd

from src.utils import load_config, write_csv

SEED = 42
CITIES = ["Mumbai", "Delhi", "Bengaluru", "Chennai", "Kolkata", "Hyderabad", "Pune", "Ahmedabad"]
CHANNELS = ["UPI", "POS", "ATM", "NETBANKING", "BRANCH"]
CATEGORIES = ["Grocery", "Fuel", "Dining", "Shopping", "Utilities", "Travel", "Health", "Transfer"]


def make_master(n_customers):
    """Customers and accounts. 'typical' (usual spend) is hidden from the pipeline."""
    rng = np.random.default_rng(SEED)
    ids = np.arange(1, n_customers + 1)
    customers = pd.DataFrame({
        "customer_id": [f"CUST{i:05d}" for i in ids],
        "age": rng.integers(18, 76, n_customers).astype(str),
        "home_city": rng.choice(CITIES, n_customers),
        "segment": rng.choice(["Retail", "Premium", "Business"], n_customers, p=[0.75, 0.15, 0.10]),
    })
    accounts = pd.DataFrame({
        "account_id": [f"ACC{i:06d}" for i in ids],
        "customer_id": customers["customer_id"],
        "branch": [f"{city} Main" for city in customers["home_city"]],
        "account_type": rng.choice(["Savings", "Current"], n_customers, p=[0.85, 0.15]),
    })
    typical = np.exp(rng.normal(np.log(1200), 0.6, n_customers))
    return customers, accounts, typical


def make_day(day, customers, accounts, typical, n_txn):
    """One day of transactions: (dirty raw data, answer key of planted fraud)."""
    rng = np.random.default_rng([SEED, day.toordinal()])
    n_cust = len(accounts)
    account_ids = accounts["account_id"].to_numpy()
    home = customers["home_city"].to_numpy()
    start = pd.Timestamp(day)

    # Normal activity. About 2% of customers spend the whole day in another city.
    today_city = home.copy()
    for i in rng.choice(n_cust, max(1, n_cust // 50), replace=False):
        today_city[i] = rng.choice([c for c in CITIES if c != home[i]])
    who = rng.integers(0, n_cust, n_txn)
    hour_weights = np.array([1, 1, 1, 1, 1, 2, 4, 6, 8, 9, 10, 10, 10, 9, 8, 8, 9, 10, 10, 9, 7, 5, 3, 2], float)
    hours = rng.choice(24, n_txn, p=hour_weights / hour_weights.sum())
    amount = typical[who] * np.exp(rng.normal(0, 0.55, n_txn))
    big = rng.random(n_txn) < 0.004                      # genuine large purchases
    amount[big] *= rng.uniform(6, 25, big.sum())
    normal = pd.DataFrame({
        "account_id": account_ids[who],
        "timestamp": start + pd.to_timedelta(hours * 3600 + rng.integers(0, 3600, n_txn), unit="s"),
        "amount": amount.round(2),
        "transaction_type": rng.choice(["DEBIT", "CREDIT"], n_txn, p=[0.85, 0.15]),
        "channel": rng.choice(CHANNELS, n_txn, p=[0.5, 0.2, 0.12, 0.13, 0.05]),
        "merchant_category": rng.choice(CATEGORIES, n_txn),
        "city": today_city[who],
        "status": rng.choice(["SUCCESS", "FAILED"], n_txn, p=[0.97, 0.03]),
        "scenario": "",
        "incident_id": "",
    })

    # Planted fraud. Some cases are deliberately subtle, so detection is not perfect.
    fraud = []
    victims = iter(rng.choice(n_cust, 14, replace=False))

    def add(i, seconds, value, scenario, number, channel="UPI", city=None, kind="DEBIT"):
        fraud.append({
            "account_id": account_ids[i], "timestamp": start + pd.Timedelta(seconds=int(seconds)),
            "amount": round(float(value), 2), "transaction_type": kind, "channel": channel,
            "merchant_category": "Transfer", "city": city or today_city[i], "status": "SUCCESS",
            "scenario": scenario, "incident_id": f"{day:%Y%m%d}-{scenario}-{number}",
        })

    def other_city(i):
        return rng.choice([c for c in CITIES if c not in (home[i], today_city[i])])

    for k in range(3):
        i = next(victims)
        factor = rng.uniform(5, 35)
        add(i, rng.integers(9, 22) * 3600, typical[i] * factor, "HIGH_AMOUNT", k)
    for k in range(2):
        i = next(victims)
        t = rng.integers(8, 22) * 3600
        for step in range(int(rng.integers(4, 9))):
            add(i, t + step * 60, typical[i] * rng.uniform(0.5, 1.5), "VELOCITY", k)
    for k in range(2):
        i = next(victims)
        add(i, rng.integers(0, 5 * 3600), max(12000, typical[i] * rng.uniform(6, 20)), "NIGHT_LARGE", k)
    for k in range(2):
        i = next(victims)
        add(i, rng.integers(10, 20) * 3600, max(12000, typical[i] * rng.uniform(5, 18)),
            "NEW_CITY", k, city=other_city(i))
    for k in range(2):
        i = next(victims)
        t = rng.integers(9, 21) * 3600
        add(i, t, typical[i], "IMPOSSIBLE_TRAVEL", k, channel="POS")
        add(i, t + rng.integers(300, 1800), typical[i] * 2, "IMPOSSIBLE_TRAVEL", k,
            channel="ATM", city=other_city(i))
    i = next(victims)
    t = rng.integers(9, 12) * 3600
    for step in range(int(rng.integers(3, 5))):
        add(i, t + step * 5400, rng.uniform(46000, 49900), "STRUCTURING", 0, channel="BRANCH", kind="CREDIT")

    df = pd.concat([normal, pd.DataFrame(fraud)], ignore_index=True)
    df = df.sort_values("timestamp", kind="stable").reset_index(drop=True)
    df.insert(0, "transaction_id", [f"TXN{day:%Y%m%d}{n:06d}" for n in range(1, len(df) + 1)])
    truth = df.loc[df["scenario"] != "", ["transaction_id", "scenario", "incident_id"]]
    raw = add_errors(df.drop(columns=["scenario", "incident_id"]), set(truth["transaction_id"]), rng)
    return raw, truth


def add_errors(df, protected_ids, rng):
    """Make the data messy, like real exports. Planted fraud rows are left intact."""
    raw = df.copy()
    raw["timestamp"] = df["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S")
    raw["amount"] = df["amount"].map("{:.2f}".format)
    raw = raw.astype(object)
    safe = np.flatnonzero(~df["transaction_id"].isin(protected_ids).to_numpy())

    def pick(share):
        return rng.choice(safe, max(1, int(len(safe) * share)), replace=False)

    for r in pick(0.03):
        raw.at[r, "amount"] = f"₹{df.at[r, 'amount']:,.2f}"
    for r in pick(0.03):
        raw.at[r, "timestamp"] = df.at[r, "timestamp"].strftime("%d/%m/%Y %H:%M:%S")
    for r in pick(0.04):
        raw.at[r, "channel"] = f" {str(raw.at[r, 'channel']).lower()} "
    for r in pick(0.03):
        raw.at[r, "transaction_type"] = {"DEBIT": "Dr", "CREDIT": "Cr"}[df.at[r, "transaction_type"]]
    for r in pick(0.02):
        raw.at[r, "city"] = {"Mumbai": "Bombay", "Bengaluru": "bangalore"}.get(
            raw.at[r, "city"], str(raw.at[r, "city"]).upper())
    for column in ["channel", "city", "merchant_category"]:
        raw.loc[pick(0.008), column] = ""
    # Each unusable error gets its own rows.
    bad = pick(0.012)
    values = [("amount", ""), ("amount", "-500.00"), ("amount", "abc"),
              ("timestamp", "not available"), ("account_id", ""), ("account_id", "ACC999999")]
    for n, r in enumerate(bad):
        column, value = values[n % len(values)]
        raw.at[r, column] = value
    duplicates = raw.iloc[pick(0.015)]
    return pd.concat([raw, duplicates], ignore_index=True)


def generate(config, days, end, customers=1000, transactions=3000):
    raw_dir, truth_dir = config["paths"]["raw"], config["paths"]["truth"]
    cust, acc, typical = make_master(customers)
    write_csv(cust, raw_dir / "customers.csv")
    write_csv(acc, raw_dir / "accounts.csv")
    for offset in range(days - 1, -1, -1):
        day = end - timedelta(days=offset)
        raw, truth = make_day(day, cust, acc, typical, transactions)
        write_csv(raw, raw_dir / f"transactions_{day:%Y-%m-%d}.csv")
        write_csv(truth, truth_dir / f"{day:%Y-%m-%d}.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate synthetic banking data")
    parser.add_argument("--days", type=int, default=45)
    parser.add_argument("--end", type=date.fromisoformat, default=date.today() - timedelta(days=1))
    parser.add_argument("--customers", type=int, default=1000)
    parser.add_argument("--transactions", type=int, default=3000)
    args = parser.parse_args()
    if args.customers < 100:
        parser.error("--customers must be at least 100")
    generate(load_config(), args.days, args.end, args.customers, args.transactions)
    print(f"Generated {args.days} day(s) of data ending {args.end}")
