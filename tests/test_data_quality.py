from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from src.signal_bot.data_quality import DataQualityError, validate_ohlcv


def _frame(start: datetime, rows: int, interval_seconds: int) -> pd.DataFrame:
    times = [start.timestamp() + index * interval_seconds for index in range(rows)]
    close = np.linspace(100.0, 110.0, rows)
    return pd.DataFrame(
        {
            "time": times,
            "open": close - 0.1,
            "high": close + 0.5,
            "low": close - 0.5,
            "close": close,
            "volume": np.linspace(1_000.0, 2_000.0, rows),
        }
    )


def test_validate_ohlcv_removes_duplicate_invalid_and_open_candle() -> None:
    now = datetime(2026, 7, 19, 12, 0, tzinfo=timezone.utc)
    frame = _frame(now - timedelta(minutes=15 * 61), 62, 15 * 60)
    duplicate = frame.iloc[[10]].copy()
    invalid = frame.iloc[[11]].copy()
    invalid["high"] = invalid["low"] - 1
    combined = pd.concat([frame, duplicate, invalid], ignore_index=True)

    clean, report = validate_ohlcv(combined, "15m", now=now, min_rows=50)

    assert len(clean) == 61
    assert report.duplicates_removed == 1
    assert report.invalid_rows_removed == 1
    assert report.incomplete_candle_removed is True
    assert clean["time"].is_monotonic_increasing
    assert clean.attrs["data_quality"]["source"] == "CryptoCompare"


def test_validate_ohlcv_rejects_stale_data() -> None:
    now = datetime(2026, 7, 19, 12, 0, tzinfo=timezone.utc)
    stale = _frame(now - timedelta(days=10), 60, 15 * 60)

    with pytest.raises(DataQualityError, match="Stale"):
        validate_ohlcv(stale, "15m", now=now)


def test_validate_ohlcv_rejects_missing_columns() -> None:
    with pytest.raises(DataQualityError, match="Missing OHLCV columns"):
        validate_ohlcv(pd.DataFrame({"time": [1], "close": [1]}), "1d")
