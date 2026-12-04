from datetime import date

import pandas as pd

from src.clean import clean_customers, clean_transactions

DAY = date(2026, 11, 1)


def row(**changes):
    base = {"transaction_id": "T1", "account_id": "ACC1", "timestamp": "2026-11-01 10:00:00",
            "amount": "100.00", "transaction_type": "DEBIT", "channel": "UPI",
            "merchant_category": "Grocery", "city": "Mumbai", "status": "SUCCESS"}
    return {**base, **changes}


def run_clean(*rows):
    return clean_transactions(pd.DataFrame(rows), {"ACC1"}, DAY, 1_000_000)


def test_repairs_formats_and_labels():
    clean, rejected, _ = run_clean(row(amount="₹1,250.50", timestamp="01/11/2026 10:00:00",
                                       transaction_type="dr", channel=" upi ", city="Bombay"))
    assert rejected.empty
    result = clean.iloc[0]
    assert result["amount"] == 1250.50
    assert result["timestamp"] == pd.Timestamp("2026-11-01 10:00:00")
    assert (result["transaction_type"], result["channel"], result["city"]) == ("DEBIT", "UPI", "Mumbai")


def test_fills_missing_labels():
    clean, _, stats = run_clean(row(channel="", city="N/A", merchant_category=""))
    assert clean.iloc[0][["channel", "city", "merchant_category"]].tolist() == ["UNKNOWN", "Unknown", "Unknown"]
    assert stats["filled_missing"] == 3


def test_rejects_invalid_rows_with_reasons():
    clean, rejected, stats = run_clean(
        row(),
        row(),
        row(transaction_id="T2", amount="-5"),
        row(transaction_id="T3", amount="abc"),
        row(transaction_id="T4", account_id="NOPE"),
        row(transaction_id="T5", timestamp="2026-12-25 10:00:00"),
        row(transaction_id="T6", amount="inf"))
    assert clean["transaction_id"].tolist() == ["T1"]
    assert rejected["reject_reason"].tolist() == [
        "exact duplicate", "amount not positive", "missing or non-numeric amount",
        "unknown account_id", "timestamp outside file date", "missing or non-numeric amount"]
    assert stats["rows_received"] == stats["rows_clean"] + stats["rows_rejected"]


def test_valid_copy_survives_broken_copy_with_same_id():
    clean, rejected, _ = run_clean(row(amount=""), row(), row(amount="200"))
    assert clean["amount"].tolist() == [100.0]
    assert "duplicate transaction_id" in rejected["reject_reason"].tolist()


def test_invalid_age_is_replaced_and_marked():
    raw = pd.DataFrame({"customer_id": ["A", "B", "C"], "age": ["30", "250", ""],
                        "home_city": ["Pune"] * 3, "segment": ["retail"] * 3})
    out = clean_customers(raw)
    assert out["age"].tolist() == [30, 30, 30]
    assert out["age_was_missing"].tolist() == [False, True, True]
