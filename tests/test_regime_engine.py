from unittest import mock

import numpy as np
import pandas as pd

from src.signal_bot import regime_engine


def _trend_frame(rows: int = 90) -> pd.DataFrame:
    close = np.linspace(100.0, 140.0, rows)
    return pd.DataFrame(
        {
            "time": np.arange(rows),
            "open": close - 0.2,
            "high": close + 0.5,
            "low": close - 0.5,
            "close": close,
            "volume": np.linspace(1_000.0, 1_500.0, rows),
        }
    )


def test_walk_forward_backtest_uses_only_past_data() -> None:
    frame = _trend_frame()
    history_lengths: list[int] = []

    def fake_evaluate(history, label, params):
        history_lengths.append(len(history))
        return regime_engine.TimeframeScore(
            label=label,
            raw_score=0.4,
            prob_buy=0.75,
            prob_sell=0.25,
            regime="trend",
            features={},
            contributions={},
            reasons=[],
            meta={"price": float(history.iloc[-1]["close"])},
        )

    with mock.patch.object(regime_engine, "evaluate_timeframe", side_effect=fake_evaluate):
        result = regime_engine.rolling_backtest(
            "BTC",
            lambda symbol, pair, timeframe: frame,
            "BTCUSDT",
            regime_engine.DEFAULT_PARAMS,
            lookback=90,
            horizon_bars=1,
            cost_bps=1,
        )

    metrics = result["backtest"]
    assert metrics["status"] == "complete"
    assert metrics["sample_size"] == 40
    assert metrics["buy_win_rate"] == 1.0
    assert metrics["expectancy"] > 0
    assert result["calibration"]["BUY"] == 1.2
    assert min(history_lengths) == 50
    assert max(history_lengths) == 89


def test_walk_forward_backtest_reports_insufficient_history() -> None:
    frame = _trend_frame(30)
    result = regime_engine.rolling_backtest(
        "BTC",
        lambda symbol, pair, timeframe: frame,
        "BTCUSDT",
        regime_engine.DEFAULT_PARAMS,
    )

    assert result["backtest"]["status"] == "insufficient_data"
    assert result["backtest"]["sample_size"] == 0
