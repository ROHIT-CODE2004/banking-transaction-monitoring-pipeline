"""Step 6 - Automate: run steps 1-5 for every new or changed daily file."""
import hashlib
import json
import time
from datetime import timedelta

import pandas as pd

from src.analyze import score_transactions
from src.clean import clean_accounts, clean_customers, clean_transactions
from src.extract import extract, find_daily_files
from src.load import build_reports, day_path, read_processed, save_day
from src.transform import HISTORY_COLUMNS, transform
from src.utils import get_logger

PIPELINE_VERSION = "1"   # increase after changing code to reprocess every day


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def signature(path, shared):
    return hashlib.sha256((shared + file_hash(path)).encode()).hexdigest()


def saved_signature(processed, day):
    marker = day_path(processed, "quality", day)
    if not marker.exists():
        return None
    return str(pd.read_csv(marker, dtype=str)["input_signature"].iloc[0])


def run(config, force=False):
    """Process pending days and return the list of dates processed."""
    paths = config["paths"]
    log = get_logger(paths["logs"])
    started = time.perf_counter()

    files = find_daily_files(paths["raw"])
    if not files:
        raise FileNotFoundError(f"No transactions_YYYY-MM-DD.csv files in {paths['raw']}")
    customers = clean_customers(extract(paths["raw"] / "customers.csv", "customers"))
    accounts = clean_accounts(extract(paths["raw"] / "accounts.csv", "accounts"),
                              set(customers["customer_id"]))

    # A day is redone when its file, the master data or the settings change.
    settings = {k: config[k] for k in ["history_days", "cleaning", "rules", "risk"]}
    shared = PIPELINE_VERSION + json.dumps(settings, sort_keys=True) \
        + file_hash(paths["raw"] / "customers.csv") + file_hash(paths["raw"] / "accounts.csv")
    signatures = {day: signature(path, shared) for day, path in files.items()}
    changed = [d for d in files
               if force or saved_signature(paths["processed"], d) != signatures[d]]
    # Later days learn from earlier ones, so they are redone too.
    pending = [d for d in files if changed and d >= changed[0]]
    log.info("Found %d daily file(s); %d to process", len(files), len(pending))

    window = timedelta(days=config["history_days"])
    history = pd.DataFrame(columns=HISTORY_COLUMNS)
    if pending:
        earlier = [read_processed(day_path(paths["processed"], "transactions", d))[HISTORY_COLUMNS]
                   for d in files if pending[0] - window <= d < pending[0]]
        if earlier:
            history = pd.concat(earlier, ignore_index=True)
        for d in pending:   # invalidate first, so an interrupted run is resumed correctly
            day_path(paths["processed"], "quality", d).unlink(missing_ok=True)

    for day in pending:
        try:
            raw = extract(files[day], "transactions")                              # 1. Extract
            clean, rejected, quality = clean_transactions(                         # 2. Clean
                raw, set(accounts["account_id"]), day, config["cleaning"]["max_amount"])
            if clean.empty:
                raise ValueError("every row was rejected; check the input file")
            if not history.empty:
                history = history[history["timestamp"] >= pd.Timestamp(day - window)]
                # A transaction ID already loaded on an earlier day is a repeat.
                repeat = clean["transaction_id"].isin(history["transaction_id"])
                if repeat.any():
                    old = clean[repeat].astype(str).assign(reject_reason="seen on an earlier day")
                    rejected = pd.concat([rejected, old], ignore_index=True)
                    clean = clean[~repeat]
                    quality["rows_clean"] -= int(repeat.sum())
                    quality["rows_rejected"] += int(repeat.sum())
                    quality["duplicates_removed"] += int(repeat.sum())
            features = transform(clean, accounts, customers, history, config["rules"])  # 3. Transform
            scored = score_transactions(features, config["rules"], config["risk"])      # 4. Analyze
            quality = {"file_date": f"{day:%Y-%m-%d}", **quality,
                       "flagged": int(scored["is_flagged"].sum()),
                       "input_signature": signatures[day]}
            save_day(paths["processed"], day, scored, rejected, quality)                # 5. Load
        except Exception:
            log.exception("Failed on %s. Reports were not updated.", day)
            raise
        new = scored[HISTORY_COLUMNS]
        history = new.copy() if history.empty else pd.concat([history, new], ignore_index=True)
        log.info("%s | received %d | clean %d | rejected %d | flagged %d", day,
                 quality["rows_received"], quality["rows_clean"],
                 quality["rows_rejected"], quality["flagged"])

    if pending or not (paths["reports"] / "monthly_summary.csv").exists():
        build_reports(paths["processed"], paths["reports"], list(files))
        log.info("Reports written to %s", paths["reports"])
    else:
        log.info("Nothing new to process")
    log.info("Finished in %.1f seconds", time.perf_counter() - started)
    return pending
