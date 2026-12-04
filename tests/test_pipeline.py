from datetime import date

import pandas as pd
import pytest

from src.generate_data import generate
from src.pipeline import run
from src.utils import ROOT, load_config


@pytest.fixture
def config(tmp_path):
    cfg = load_config(ROOT / "config.yaml", base_dir=tmp_path)
    generate(cfg, days=3, end=date(2026, 11, 3), customers=100, transactions=300)
    return cfg


def reports(cfg, name):
    return pd.read_csv(cfg["paths"]["reports"] / f"{name}.csv")


def test_end_to_end_and_safe_rerun(config):
    assert len(run(config)) == 3
    first = reports(config, "clean_transactions")
    assert first["transaction_id"].is_unique
    quality = reports(config, "data_quality")
    assert (quality["rows_received"] == quality["rows_clean"] + quality["rows_rejected"]).all()
    assert run(config) == []                       # nothing new
    assert len(run(config, force=True)) == 3
    pd.testing.assert_frame_equal(first, reports(config, "clean_transactions"))


def test_changed_day_also_reprocesses_later_days(config):
    run(config)
    path = config["paths"]["raw"] / "transactions_2026-11-02.csv"
    path.write_text("\n".join(path.read_text(encoding="utf-8").splitlines()[:-1]) + "\n",
                    encoding="utf-8")
    assert run(config) == [date(2026, 11, 2), date(2026, 11, 3)]


def test_bad_file_stops_the_run_and_can_be_fixed(config):
    run(config)
    path = config["paths"]["raw"] / "transactions_2026-11-02.csv"
    good = path.read_text(encoding="utf-8")
    path.write_text("wrong_column\n1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing columns"):
        run(config)
    path.write_text(good, encoding="utf-8")
    assert run(config) == [date(2026, 11, 2), date(2026, 11, 3)]
