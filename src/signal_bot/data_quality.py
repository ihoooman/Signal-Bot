"""Validation helpers for OHLCV data used by the signal engine.

The signal engine must only evaluate closed, ordered, and sufficiently fresh
candles.  Keeping these checks in one module makes the data contract explicit
and prevents provider-specific quirks from leaking into the indicators.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Mapping

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = ("time", "open", "high", "low", "close", "volume")
TIMEFRAME_SECONDS: Mapping[str, int] = {
    "1d": 24 * 60 * 60,
    "4h": 4 * 60 * 60,
    "15m": 15 * 60,
}


class DataQualityError(RuntimeError):
    """Raised when market data is unsafe to use for signal generation."""


@dataclass(frozen=True)
class DataQualityReport:
    timeframe: str
    rows_received: int
    rows_usable: int
    duplicates_removed: int
    invalid_rows_removed: int
    incomplete_candle_removed: bool
    last_closed_at: str
    age_seconds: float
    source: str = "CryptoCompare"

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _utc_now(now: datetime | None) -> datetime:
    if now is None:
        return datetime.now(timezone.utc)
    if now.tzinfo is None:
        return now.replace(tzinfo=timezone.utc)
    return now.astimezone(timezone.utc)


def _normalise_epoch_seconds(series: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce")
    # Provider timestamps are normally seconds.  Accept milliseconds as a
    # defensive measure without silently accepting other units.
    milliseconds = numeric.abs() >= 100_000_000_000
    numeric.loc[milliseconds] = numeric.loc[milliseconds] / 1000.0
    return numeric


def validate_ohlcv(
    frame: pd.DataFrame,
    timeframe: str,
    *,
    now: datetime | None = None,
    min_rows: int = 50,
    max_age_intervals: float = 2.5,
    source: str = "CryptoCompare",
) -> tuple[pd.DataFrame, DataQualityReport]:
    """Return a safe copy of ``frame`` and a machine-readable quality report.

    The final in-progress candle is removed using the provider's candle-open
    timestamp.  A frame that is malformed, stale, or too short is rejected
    rather than converted into a low-confidence trading idea.
    """

    if timeframe not in TIMEFRAME_SECONDS:
        raise DataQualityError(f"Unsupported timeframe for validation: {timeframe}")
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise DataQualityError(f"No OHLCV data returned for {timeframe}")

    missing = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if missing:
        raise DataQualityError(f"Missing OHLCV columns for {timeframe}: {', '.join(missing)}")

    rows_received = len(frame)
    clean = frame.loc[:, REQUIRED_COLUMNS].copy()
    clean["time"] = _normalise_epoch_seconds(clean["time"])
    for column in REQUIRED_COLUMNS[1:]:
        clean[column] = pd.to_numeric(clean[column], errors="coerce")

    finite_mask = np.isfinite(clean.loc[:, REQUIRED_COLUMNS].to_numpy(dtype=float)).all(axis=1)
    price_mask = (
        (clean["open"] > 0)
        & (clean["high"] > 0)
        & (clean["low"] > 0)
        & (clean["close"] > 0)
        & (clean["volume"] >= 0)
        & (clean["high"] >= clean[["open", "close", "low"]].max(axis=1))
        & (clean["low"] <= clean[["open", "close", "high"]].min(axis=1))
    )
    valid_mask = finite_mask & price_mask
    invalid_rows_removed = int((~valid_mask).sum())
    clean = clean.loc[valid_mask].sort_values("time", kind="stable")

    before_dedupe = len(clean)
    clean = clean.drop_duplicates(subset="time", keep="last").reset_index(drop=True)
    duplicates_removed = before_dedupe - len(clean)

    now_utc = _utc_now(now)
    now_epoch = now_utc.timestamp()
    interval_seconds = TIMEFRAME_SECONDS[timeframe]
    incomplete_removed = False
    if not clean.empty and float(clean.iloc[-1]["time"]) + interval_seconds > now_epoch:
        clean = clean.iloc[:-1].reset_index(drop=True)
        incomplete_removed = True

    if len(clean) < min_rows:
        raise DataQualityError(
            f"Insufficient closed candles for {timeframe}: {len(clean)} < {min_rows}"
        )

    last_open_epoch = float(clean.iloc[-1]["time"])
    last_closed_epoch = last_open_epoch + interval_seconds
    age_seconds = max(0.0, now_epoch - last_closed_epoch)
    if age_seconds > interval_seconds * max_age_intervals:
        raise DataQualityError(f"Stale {timeframe} candles: latest close is {age_seconds:.0f}s old")

    last_closed_at = datetime.fromtimestamp(last_closed_epoch, timezone.utc).isoformat()
    report = DataQualityReport(
        timeframe=timeframe,
        rows_received=rows_received,
        rows_usable=len(clean),
        duplicates_removed=duplicates_removed,
        invalid_rows_removed=invalid_rows_removed,
        incomplete_candle_removed=incomplete_removed,
        last_closed_at=last_closed_at,
        age_seconds=age_seconds,
        source=source,
    )
    clean.attrs["data_quality"] = report.to_dict()
    return clean, report


__all__ = [
    "DataQualityError",
    "DataQualityReport",
    "REQUIRED_COLUMNS",
    "TIMEFRAME_SECONDS",
    "validate_ohlcv",
]
