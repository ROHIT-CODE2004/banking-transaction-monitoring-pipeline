import pandas as pd

from src.analyze import score_transactions
from src.transform import HISTORY_COLUMNS, transform
from src.utils import load_config

CONFIG = load_config()
ACCOUNTS = pd.DataFrame({"account_id": ["ACC1"], "customer_id": ["C1"],
                         "branch": ["Pune Main"], "account_type": ["Savings"]})
CUSTOMERS = pd.DataFrame({"customer_id": ["C1"], "age": [30], "age_was_missing": [False],
                          "home_city": ["Pune"], "segment": ["Retail"]})


def txns(rows, prefix="T"):
    base = {"account_id": "ACC1", "amount": 500.0, "transaction_type": "DEBIT", "channel": "UPI",
            "merchant_category": "Grocery", "city": "Pune", "status": "SUCCESS"}
    out = pd.DataFrame([{**base, **r, "transaction_id": f"{prefix}{i}"} for i, r in enumerate(rows)])
    out["timestamp"] = pd.to_datetime(out["timestamp"])
    return out


def history(rows=None):
    rows = rows or [{"timestamp": f"2026-10-{d:02d} 12:00:00"} for d in range(1, 11)]
    return txns(rows, "H").assign(customer_id="C1")[HISTORY_COLUMNS]


def score(rows, past=None):
    past = history() if past is None else past
    features = transform(txns(rows), ACCOUNTS, CUSTOMERS, past, CONFIG["rules"])
    return score_transactions(features, CONFIG["rules"], CONFIG["risk"])


def test_normal_transaction_is_not_flagged():
    assert not score([{"timestamp": "2026-11-01 12:00:00"}])["is_flagged"].any()


def test_high_amount_is_flagged_with_reason():
    result = score([{"timestamp": "2026-11-01 12:00:00", "amount": 30000.0}]).iloc[0]
    assert result["is_flagged"]
    assert "HIGH_AMOUNT" in result["rules_triggered"]
    assert "60.0x" in result["flag_reason"]


def test_new_customer_is_not_judged_without_history():
    empty = pd.DataFrame(columns=HISTORY_COLUMNS)
    assert not score([{"timestamp": "2026-11-01 12:00:00", "amount": 90000.0}], empty)["is_flagged"].any()


def test_velocity_flags_fifth_debit():
    result = score([{"timestamp": f"2026-11-01 12:0{m}:00"} for m in range(5)])
    assert result["is_flagged"].tolist() == [False] * 4 + [True]


def test_velocity_works_across_midnight():
    past = history([{"timestamp": f"2026-10-31 23:5{m}:00"} for m in range(6, 10)])
    assert score([{"timestamp": "2026-11-01 00:01:00"}], past)["is_flagged"].all()


def test_impossible_travel():
    result = score([{"timestamp": "2026-11-01 12:00:00", "channel": "POS"},
                    {"timestamp": "2026-11-01 12:20:00", "channel": "ATM", "city": "Delhi"}])
    assert result["is_flagged"].tolist() == [False, True]


def test_structuring():
    result = score([{"timestamp": f"2026-11-01 {h}:00:00", "amount": 49000.0,
                     "channel": "BRANCH", "transaction_type": "CREDIT"} for h in (10, 12, 14)])
    assert result["is_flagged"].tolist() == [False, False, True]
