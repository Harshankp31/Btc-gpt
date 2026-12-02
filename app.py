import pandas as pd


def add_prev_hl_signals(df: pd.DataFrame, lookback: int = 10, buffer_pts: float = 20.0) -> pd.DataFrame:
    out = df.copy()
    out["prev_high"] = out["high"].rolling(lookback).max().shift(1)
    out["prev_low"] = out["low"].rolling(lookback).min().shift(1)

    # Buy bounce / sweep-and-reclaim near previous low
    out["buy_prev_low"] = (
        (out["low"] <= out["prev_low"] + buffer_pts)
        & (out["close"] > out["prev_low"])
    )

    # Sell rejection / sweep-and-reject near previous high
    out["sell_prev_high"] = (
        (out["high"] >= out["prev_high"] - buffer_pts)
        & (out["close"] < out["prev_high"])
    )
    return out
