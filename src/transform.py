"""Step 3 - Transform: join tables and build behaviour features.

All features are column operations (no row-by-row loops), and "usual behaviour"
is learned only from earlier days, so today's fraud cannot hide itself.
"""
import numpy as np
import pandas as pd

HISTORY_COLUMNS = ["transaction_id", "account_id", "customer_id", "timestamp", "amount",
                   "transaction_type", "channel", "city", "status"]
CARD_CHANNELS = ["POS", "ATM"]   # the customer has to be physically present


def enrich(clean, accounts, customers):
    df = clean.merge(accounts, on="account_id", how="left", validate="many_to_one")
    df = df.merge(customers, on="customer_id", how="left", validate="many_to_one")
    ts = df["timestamp"]
    df["date"] = ts.dt.strftime("%Y-%m-%d")
    df["month"] = ts.dt.strftime("%Y-%m")
    df["hour"] = ts.dt.hour
    df["day_name"] = ts.dt.day_name()
    df["is_weekend"] = ts.dt.dayofweek >= 5
    df["age_group"] = pd.cut(df["age"], [0, 25, 35, 50, 65, 200],
                             labels=["18-25", "26-35", "36-50", "51-65", "66+"]).astype(str)
    df.loc[df["age_was_missing"], "age_group"] = "Unknown"
    df["amount_band"] = pd.cut(df["amount"], [0, 500, 2000, 10000, 50000, np.inf],
                               labels=["0-500", "501-2K", "2K-10K", "10K-50K", "50K+"]).astype(str)
    df["signed_amount"] = np.where(df["transaction_type"] == "DEBIT", -df["amount"], df["amount"])
    df.loc[df["status"] != "SUCCESS", "signed_amount"] = 0.0
    return df


def add_baseline(df, history):
    """Compare each transaction with the customer's earlier successful debits."""
    past = history[(history["transaction_type"] == "DEBIT") & (history["status"] == "SUCCESS")]
    profile = past.groupby("customer_id")["amount"].agg(
        prior_txn_count="count", prior_median_amount="median").reset_index()
    df = df.merge(profile, on="customer_id", how="left", validate="many_to_one")
    df["prior_txn_count"] = df["prior_txn_count"].fillna(0).astype(int)
    df["amount_ratio"] = (df["amount"] / df["prior_median_amount"]).round(2)

    seen = history.loc[history["status"] == "SUCCESS", ["customer_id", "city"]].drop_duplicates()
    seen_pairs = pd.MultiIndex.from_frame(seen)
    pairs = pd.MultiIndex.from_frame(df[["customer_id", "city"]])
    df["is_new_city"] = (~pairs.isin(seen_pairs)) & (df["city"] != "Unknown") \
        & (df["city"] != df["home_city"]) & (df["prior_txn_count"] > 0)
    return df


def _rolling_count(frame, window):
    """Per account: how many rows fall in the time window ending at each row."""
    frame = frame.sort_values(["account_id", "timestamp", "transaction_id"])
    counts = frame.assign(one=1).groupby("account_id", sort=True) \
        .rolling(window, on="timestamp")["one"].sum()
    return pd.Series(counts.to_numpy().astype(int), index=frame["transaction_id"].to_numpy())


def add_time_features(df, history, rules):
    """Window features. Recent history is included so patterns crossing midnight count."""
    lookback = df["timestamp"].min() - pd.Timedelta(
        hours=max(rules["structuring"]["window_hours"], 1))
    recent = history[history["timestamp"] >= lookback]
    both = pd.concat([recent[HISTORY_COLUMNS], df[HISTORY_COLUMNS]], ignore_index=True) \
        if not recent.empty else df[HISTORY_COLUMNS].copy()

    debits = both[both["transaction_type"] == "DEBIT"]
    velocity = _rolling_count(debits, f"{rules['velocity']['window_minutes']}min")

    s = rules["structuring"]
    near_limit = both[(both["transaction_type"] == "CREDIT") & (both["status"] == "SUCCESS")
                      & both["channel"].isin(["BRANCH", "ATM"])
                      & (both["amount"] >= s["lower"]) & (both["amount"] < s["upper"])]
    structuring = _rolling_count(near_limit, f"{s['window_hours']}h")

    card = both[both["channel"].isin(CARD_CHANNELS) & (both["status"] == "SUCCESS")
                & (both["city"] != "Unknown")].sort_values(
                    ["account_id", "timestamp", "transaction_id"])
    previous = card.groupby("account_id")[["timestamp", "city"]].shift()
    card = card.assign(
        minutes_since_card=(card["timestamp"] - previous["timestamp"]).dt.total_seconds() / 60,
        previous_card_city=previous["city"]).set_index("transaction_id")

    ids = df["transaction_id"]
    df["debits_in_window"] = ids.map(velocity).fillna(0).astype(int)
    df["near_limit_deposits"] = ids.map(structuring).fillna(0).astype(int)
    df["minutes_since_card"] = ids.map(card["minutes_since_card"]).round(1)
    df["previous_card_city"] = ids.map(card["previous_card_city"]).fillna("")
    return df


def transform(clean, accounts, customers, history, rules):
    df = enrich(clean, accounts, customers)
    df = add_baseline(df, history)
    df = add_time_features(df, history, rules)
    return df.sort_values(["timestamp", "transaction_id"]).reset_index(drop=True)
