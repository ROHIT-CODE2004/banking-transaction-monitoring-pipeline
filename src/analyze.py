"""Step 4 - Analyze: apply explainable fraud rules and build summaries."""
import numpy as np
import pandas as pd


def rule_results(df, rules):
    """Return {rule name: (boolean mask, explanation for each row)}."""
    debit = df["transaction_type"] == "DEBIT"
    known = df["prior_txn_count"] >= rules["min_history"]
    ratio = df["amount_ratio"].fillna(0)
    amount = df["amount"]
    results = {}

    def large(rule):
        return debit & known & (ratio >= rule["multiplier"]) & (amount >= rule["min_amount"])

    def times(text):
        return ratio.map(lambda r: f"{text} ({r:.1f}x usual spend)")

    r = rules["high_amount"]
    results["HIGH_AMOUNT"] = (large(r), times("Unusually large debit"))

    r = rules["velocity"]
    results["VELOCITY"] = (
        debit & (df["debits_in_window"] >= r["min_count"]),
        df["debits_in_window"].map(lambda n: f"{n} debits within {r['window_minutes']} minutes"))

    r = rules["night_large"]
    night = df["hour"].ge(r["start_hour"]) & df["hour"].lt(r["end_hour"])
    results["NIGHT_LARGE"] = (large(r) & night, times("Large debit at night"))

    r = rules["new_city_large"]
    results["NEW_CITY_LARGE"] = (
        large(r) & df["is_new_city"],
        "Large debit in a city new for this customer: " + df["city"].astype(str))

    r = rules["impossible_travel"]
    results["IMPOSSIBLE_TRAVEL"] = (
        (df["minutes_since_card"] <= r["window_minutes"])
        & (df["previous_card_city"] != "") & (df["previous_card_city"] != df["city"]),
        "Card used in " + df["previous_card_city"].astype(str) + " and then " + df["city"].astype(str)
        + " within " + str(r["window_minutes"]) + " minutes")

    r = rules["structuring"]
    results["STRUCTURING"] = (
        df["near_limit_deposits"] >= r["min_count"],
        df["near_limit_deposits"].map(
            lambda n: f"{n} deposits just below {r['upper']} in {r['window_hours']} hours"))
    return results


def score_transactions(df, rules, risk):
    out = df.copy()
    score = np.zeros(len(out), dtype=int)
    names = pd.Series("", index=out.index)
    reasons = pd.Series("", index=out.index)
    for name, (mask, explanation) in rule_results(out, rules).items():
        mask = mask.fillna(False).astype(bool)
        score += mask.to_numpy() * rules[name.lower()]["points"]
        names[mask] = names[mask] + name + "; "
        reasons[mask] = reasons[mask] + explanation[mask] + "; "
    out["risk_score"] = np.minimum(score, 100)
    out["is_flagged"] = out["risk_score"] >= risk["flag_score"]
    out["risk_level"] = np.select(
        [out["risk_score"] >= risk["high_score"], out["is_flagged"], out["risk_score"] > 0],
        ["HIGH", "MEDIUM", "LOW"], default="NONE")
    out["rules_triggered"] = names.str.rstrip("; ")
    out["flag_reason"] = reasons.str.rstrip("; ")
    return out


def summarise(df, keys):
    """KPIs for any grouping. Money totals count successful transactions only."""
    ok = df["status"] == "SUCCESS"
    work = df.assign(
        debit_value=df["amount"].where(ok & (df["transaction_type"] == "DEBIT"), 0),
        credit_value=df["amount"].where(ok & (df["transaction_type"] == "CREDIT"), 0),
        failed=~ok,
        flagged_value=df["amount"].where(df["is_flagged"], 0))
    result = work.groupby(keys, as_index=False).agg(
        transactions=("transaction_id", "count"),
        active_customers=("customer_id", "nunique"),
        debit_amount=("debit_value", "sum"),
        credit_amount=("credit_value", "sum"),
        failed_transactions=("failed", "sum"),
        flagged_transactions=("is_flagged", "sum"),
        flagged_amount=("flagged_value", "sum"))
    result["flag_rate_pct"] = (100 * result["flagged_transactions"] / result["transactions"]).round(3)
    return result.round(2)


def customer_risk(flagged):
    columns = ["customer_id", "segment", "home_city", "flagged_transactions",
               "flagged_amount", "max_risk_score", "last_flagged"]
    if flagged.empty:
        return pd.DataFrame(columns=columns)
    return flagged.groupby(["customer_id", "segment", "home_city"], as_index=False).agg(
        flagged_transactions=("transaction_id", "count"),
        flagged_amount=("amount", "sum"),
        max_risk_score=("risk_score", "max"),
        last_flagged=("timestamp", "max"),
    ).sort_values(["max_risk_score", "flagged_amount"], ascending=False).round({"flagged_amount": 2})
