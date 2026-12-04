"""Step 5 - Load: save one file per day, then rebuild the dashboard CSVs.

Re-running a day overwrites its files, so results are never duplicated.
The quality file is written last and marks the day as complete.
"""
import pandas as pd

from src.analyze import customer_risk, summarise
from src.utils import write_csv

PARTS = ["transactions", "rejected", "quality"]


def day_path(processed, part, day):
    return processed / part / f"{day:%Y-%m-%d}.csv"


def save_day(processed, day, scored, rejected, quality):
    marker = day_path(processed, "quality", day)
    marker.unlink(missing_ok=True)
    write_csv(scored, day_path(processed, "transactions", day))
    write_csv(rejected, day_path(processed, "rejected", day))
    write_csv(pd.DataFrame([quality]), marker)


def read_processed(path):
    df = pd.read_csv(path, parse_dates=["timestamp"], keep_default_na=False,
                     na_values={"prior_median_amount": [""], "amount_ratio": [""],
                                "minutes_since_card": [""]})
    return df


def build_reports(processed, reports, days):
    """Combine the completed days. Only one day is held in memory at a time,
    except for the compact summaries and the (small) flagged list."""
    reports.mkdir(parents=True, exist_ok=True)
    clean_path = reports / "clean_transactions.csv"
    clean_temp = clean_path.with_suffix(".tmp")
    daily, branch, channel, flagged, rejected, quality = [], [], [], [], [], []

    for number, day in enumerate(days):
        df = read_processed(day_path(processed, "transactions", day))
        df.to_csv(clean_temp, mode="w" if number == 0 else "a", header=number == 0, index=False)
        daily.append(summarise(df, ["date"]))
        branch.append(summarise(df, ["date", "branch"]))
        channel.append(summarise(df, ["date", "channel"]))
        flagged.append(df[df["is_flagged"]])
        bad = pd.read_csv(day_path(processed, "rejected", day), dtype=str, keep_default_na=False)
        rejected.append(bad.assign(file_date=f"{day:%Y-%m-%d}"))
        quality.append(pd.read_csv(day_path(processed, "quality", day)))
    clean_temp.replace(clean_path)

    flagged = pd.concat(flagged, ignore_index=True)
    daily = pd.concat(daily, ignore_index=True)
    write_csv(flagged, reports / "flagged_transactions.csv")
    write_csv(pd.concat(rejected, ignore_index=True), reports / "rejected_records.csv")
    write_csv(pd.concat(quality, ignore_index=True).drop(columns="input_signature"),
              reports / "data_quality.csv")
    write_csv(daily, reports / "daily_summary.csv")
    write_csv(pd.concat(branch, ignore_index=True), reports / "branch_summary.csv")
    write_csv(pd.concat(channel, ignore_index=True), reports / "channel_summary.csv")
    write_csv(monthly_summary(daily, processed, days), reports / "monthly_summary.csv")
    write_csv(customer_risk(flagged), reports / "customer_risk.csv")


def monthly_summary(daily, processed, days):
    work = daily.assign(month=daily["date"].str[:7])
    sums = ["transactions", "debit_amount", "credit_amount", "failed_transactions",
            "flagged_transactions", "flagged_amount"]
    monthly = work.groupby("month", as_index=False).agg(
        days_processed=("date", "nunique"), **{c: (c, "sum") for c in sums})
    # Unique customers cannot be added up across days, so count them from the IDs.
    ids = pd.concat([pd.read_csv(day_path(processed, "transactions", d),
                                 usecols=["month", "customer_id"]).drop_duplicates() for d in days])
    unique = ids.groupby("month")["customer_id"].nunique()
    monthly["active_customers"] = monthly["month"].map(unique)
    monthly["flag_rate_pct"] = (100 * monthly["flagged_transactions"] / monthly["transactions"]).round(3)
    return monthly.round(2)


def write_monthly_report(reports, month):
    """A short readable report for one month (format YYYY-MM)."""
    monthly = pd.read_csv(reports / "monthly_summary.csv")
    row = monthly[monthly["month"] == month]
    if row.empty:
        raise ValueError(f"No processed data for month {month}")
    row = row.iloc[0]
    flagged = pd.read_csv(reports / "flagged_transactions.csv")
    flagged = flagged[flagged["month"] == month]
    lines = [
        f"# Monthly transaction monitoring report: {month}", "",
        f"- Days processed: {int(row['days_processed'])}",
        f"- Transactions: {int(row['transactions']):,}",
        f"- Active customers: {int(row['active_customers']):,}",
        f"- Successful debits: INR {row['debit_amount']:,.2f}",
        f"- Successful credits: INR {row['credit_amount']:,.2f}",
        f"- Flagged transactions: {int(row['flagged_transactions']):,} ({row['flag_rate_pct']}%)",
        f"- Flagged amount: INR {row['flagged_amount']:,.2f}", "",
        "## Flags by rule", "", "| Rule | Transactions |", "|---|---|",
    ]
    counts = flagged["rules_triggered"].str.split("; ").explode().value_counts()
    lines += [f"| {rule} | {count} |" for rule, count in counts.items()]
    path = reports / f"monthly_report_{month}.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
