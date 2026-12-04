"""Measure the rules against the planted fraud in the synthetic data.

Usage:  python -m src.evaluate
"""
import pandas as pd

from src.utils import load_config, write_csv


def evaluate(scored, truth, warmup_days):
    """Skip the first days, when there is not yet enough history to judge."""
    days = sorted(scored["date"].unique())[warmup_days:]
    if not days:
        raise ValueError("Not enough days to evaluate; process more than the warm-up period")
    scored = scored[scored["date"].isin(days)]
    truth = truth[truth["transaction_id"].str[3:11].isin([d.replace("-", "") for d in days])]
    merged = scored[["transaction_id", "is_flagged"]].merge(truth, on="transaction_id", how="left")
    fraud = merged["scenario"].notna()
    true_alarms = int((fraud & merged["is_flagged"]).sum())
    flagged = int(merged["is_flagged"].sum())
    incidents = merged[fraud].groupby(["scenario", "incident_id"])["is_flagged"].any()
    by_scenario = incidents.groupby("scenario").agg(incidents="count", caught="sum").reset_index()
    by_scenario["caught_pct"] = (100 * by_scenario["caught"] / by_scenario["incidents"]).round(1)
    overall = {
        "days_evaluated": len(days),
        "transactions": len(merged),
        "flagged": flagged,
        "false_alarms": flagged - true_alarms,
        "precision_pct": round(100 * true_alarms / flagged, 1) if flagged else 0.0,
        "incidents": len(incidents),
        "incidents_caught": int(incidents.sum()),
        "incident_recall_pct": round(100 * incidents.mean(), 1) if len(incidents) else 0.0,
        "transaction_recall_pct": round(100 * true_alarms / fraud.sum(), 1) if fraud.any() else 0.0,
    }
    return overall, by_scenario


if __name__ == "__main__":
    config = load_config()
    paths = config["paths"]
    scored = pd.read_csv(paths["reports"] / "clean_transactions.csv",
                         usecols=["transaction_id", "date", "is_flagged"])
    truth = pd.concat([pd.read_csv(p) for p in sorted(paths["truth"].glob("*.csv"))])
    overall, by_scenario = evaluate(scored, truth, warmup_days=7)
    for key, value in overall.items():
        print(f"{key:24}{value}")
    print("\n" + by_scenario.to_string(index=False))
    write_csv(pd.DataFrame([overall]), paths["reports"] / "evaluation_overall.csv")
    write_csv(by_scenario, paths["reports"] / "evaluation_by_scenario.csv")
