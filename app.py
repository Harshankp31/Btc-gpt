import numpy as np
import pandas as pd


def add_smc_features(df: pd.DataFrame, swing_lookback: int = 3, ob_max_age_bars: int = 40) -> pd.DataFrame:
    out = df.copy()
    win = swing_lookback * 2 + 1

    out["swing_high"] = out["high"].rolling(win, center=True).max()
    out["swing_low"] = out["low"].rolling(win, center=True).min()

    out["last_swing_high"] = out["swing_high"].ffill().shift(1)
    out["last_swing_low"] = out["swing_low"].ffill().shift(1)
    out["ema_200"] = out["close"].ewm(span=200, adjust=False).mean()

    # Break of Structure (BOS)
    out["bull_bos"] = (out["close"] > out["last_swing_high"]) & (out["close"].shift(1) <= out["last_swing_high"])
    out["bear_bos"] = (out["close"] < out["last_swing_low"]) & (out["close"].shift(1) >= out["last_swing_low"])

    # Liquidity Sweep
    out["bull_sweep"] = (out["low"] < out["last_swing_low"]) & (out["close"] > out["last_swing_low"])
    out["bear_sweep"] = (out["high"] > out["last_swing_high"]) & (out["close"] < out["last_swing_high"])

    # Order Block zones formed on BOS (previous candle range)
    out["bull_ob_top"] = pd.Series(
        np.where(out["bull_bos"], out["high"].shift(1), np.nan), index=out.index
    ).ffill(limit=ob_max_age_bars)
    out["bull_ob_bot"] = pd.Series(
        np.where(out["bull_bos"], out["low"].shift(1), np.nan), index=out.index
    ).ffill(limit=ob_max_age_bars)

    out["bear_ob_top"] = pd.Series(
        np.where(out["bear_bos"], out["high"].shift(1), np.nan), index=out.index
    ).ffill(limit=ob_max_age_bars)
    out["bear_ob_bot"] = pd.Series(
        np.where(out["bear_bos"], out["low"].shift(1), np.nan), index=out.index
    ).ffill(limit=ob_max_age_bars)

    # 3-candle Fair Value Gap (FVG)
    out["bull_fvg_top"] = pd.Series(
        np.where(out["high"].shift(2) < out["low"], out["low"], np.nan), index=out.index
    ).ffill(limit=ob_max_age_bars)
    out["bull_fvg_bot"] = pd.Series(
        np.where(out["high"].shift(2) < out["low"], out["high"].shift(2), np.nan), index=out.index
    ).ffill(limit=ob_max_age_bars)

    out["bear_fvg_top"] = pd.Series(
        np.where(out["low"].shift(2) > out["high"], out["low"].shift(2), np.nan), index=out.index
    ).ffill(limit=ob_max_age_bars)
    out["bear_fvg_bot"] = pd.Series(
        np.where(out["low"].shift(2) > out["high"], out["high"], np.nan), index=out.index
    ).ffill(limit=ob_max_age_bars)

    # 0.5 Range Equilibrium
    range_high = out["high"].rolling(30).max()
    range_low = out["low"].rolling(30).min()
    out["eq_05"] = range_low + 0.5 * (range_high - range_low)
    return out


def _zone_retested(low: float, high: float, bot: float, top: float, buffer_pts: float = 0.0) -> bool:
    if pd.isna(bot) or pd.isna(top):
        return False
    zone_low = min(bot, top) - buffer_pts
    zone_high = max(bot, top) + buffer_pts
    return (high >= zone_low) and (low <= zone_high)


def run_smc_backtest(
    df: pd.DataFrame,
    rr_ratio: float = 2.0,
    sl_points: float = 250.0,
    fee_rate: float = 0.0005,
    slippage_points: float = 10.0,
    max_daily_sl: int = 4,
    skip_weekends: bool = True,
    swing_lookback: int = 3,
    ob_max_age_bars: int = 40,
    ob_buffer_pts: float = 35.0,
    structure_lookback: int = 15,
    ob_mode: str = "ob_or_fvg",  # "require_ob" | "ob_or_fvg" | "off"
    use_ema200: bool = False,
    use_eq05: bool = False,
) -> tuple[pd.DataFrame, dict, dict]:
    data = add_smc_features(df, swing_lookback=swing_lookback, ob_max_age_bars=ob_max_age_bars)
    trades = []
    in_position = None
    daily_sl_count: dict[str, int] = {}

    debug_counts = {
        "bull_bos": int(data["bull_bos"].sum()),
        "bear_bos": int(data["bear_bos"].sum()),
        "bull_sweep": int(data["bull_sweep"].sum()),
        "bear_sweep": int(data["bear_sweep"].sum()),
    }

    for i in range(40, len(data)):
        row = data.iloc[i]
        ts = row["timestamp"]
        day_key = ts.strftime("%Y-%m-%d")

        if skip_weekends and ts.weekday() >= 5:
            continue

        if in_position is not None:
            side = in_position["side"]
            sl = in_position["sl"]
            tp = in_position["tp"]
            exit_price = None
            outcome = None

            if side == "LONG":
                if row["low"] <= sl:
                    exit_price = sl - slippage_points
                    outcome = "LOSS"
                elif row["high"] >= tp:
                    exit_price = tp - slippage_points
                    outcome = "WIN"
            else:
                if row["high"] >= sl:
                    exit_price = sl + slippage_points
                    outcome = "LOSS"
                elif row["low"] <= tp:
                    exit_price = tp + slippage_points
                    outcome = "WIN"

            if outcome is not None:
                entry_p = in_position["entry"]
                raw_pnl = (exit_price - entry_p) if side == "LONG" else (entry_p - exit_price)
                fees = (entry_p + exit_price) * fee_rate
                net_pnl = raw_pnl - fees

                if outcome == "LOSS":
                    daily_sl_count[day_key] = daily_sl_count.get(day_key, 0) + 1

                trades.append(
                    {
                        "entry_time": in_position["entry_time"],
                        "exit_time": ts,
                        "side": side,
                        "entry": round(entry_p, 2),
                        "sl": round(sl, 2),
                        "tp": round(tp, 2),
                        "exit": round(exit_price, 2),
                        "fees_pts": round(fees, 2),
                        "net_pnl_pts": round(net_pnl, 2),
                        "outcome": outcome,
                    }
                )
                in_position = None
            continue

        if daily_sl_count.get(day_key, 0) >= max_daily_sl:
            continue

        win_slice = data.iloc[max(0, i - structure_lookback) : i + 1]
        bull_struct_ok = bool(win_slice["bull_sweep"].any() or win_slice["bull_bos"].any())
        bear_struct_ok = bool(win_slice["bear_sweep"].any() or win_slice["bear_bos"].any())

        bull_ob_hit = _zone_retested(row["low"], row["high"], row["bull_ob_bot"], row["bull_ob_top"], ob_buffer_pts)
        bear_ob_hit = _zone_retested(row["low"], row["high"], row["bear_ob_bot"], row["bear_ob_top"], ob_buffer_pts)

        bull_fvg_hit = _zone_retested(row["low"], row["high"], row["bull_fvg_bot"], row["bull_fvg_top"], ob_buffer_pts)
        bear_fvg_hit = _zone_retested(row["low"], row["high"], row["bear_fvg_bot"], row["bear_fvg_top"], ob_buffer_pts)

        if ob_mode == "require_ob":
            bull_poi_ok = bull_ob_hit
            bear_poi_ok = bear_ob_hit
        elif ob_mode == "ob_or_fvg":
            bull_poi_ok = bull_ob_hit or bull_fvg_hit
            bear_poi_ok = bear_ob_hit or bear_fvg_hit
        else:  # "off"
            bull_poi_ok = bull_fvg_hit
            bear_poi_ok = bear_fvg_hit

        ema_bull_ok = (pd.notna(row["ema_200"]) and row["close"] > row["ema_200"]) if use_ema200 else True
        ema_bear_ok = (pd.notna(row["ema_200"]) and row["close"] < row["ema_200"]) if use_ema200 else True

        eq_bull_ok = (pd.notna(row["eq_05"]) and row["close"] <= row["eq_05"]) if use_eq05 else True
        eq_bear_ok = (pd.notna(row["eq_05"]) and row["close"] >= row["eq_05"]) if use_eq05 else True

        if bull_struct_ok and bull_poi_ok and ema_bull_ok and eq_bull_ok:
            entry_price = row["close"] + slippage_points
            in_position = {
                "side": "LONG",
                "entry": entry_price,
                "sl": entry_price - sl_points,
                "tp": entry_price + (sl_points * rr_ratio),
                "entry_time": ts,
            }
        elif bear_struct_ok and bear_poi_ok and ema_bear_ok and eq_bear_ok:
            entry_price = row["close"] - slippage_points
            in_position = {
                "side": "SHORT",
                "entry": entry_price,
                "sl": entry_price + sl_points,
                "tp": entry_price - (sl_points * rr_ratio),
                "entry_time": ts,
            }

    trades_df = pd.DataFrame(trades)
    if trades_df.empty:
        return trades_df, {
            "total_trades": 0,
            "win_rate_pct": 0.0,
            "net_pnl_pts": 0.0,
            "max_drawdown_pts": 0.0,
            "max_losing_streak": 0,
        }, debug_counts

    trades_df["cum_pnl_pts"] = trades_df["net_pnl_pts"].cumsum()
    trades_df["peak_pnl"] = trades_df["cum_pnl_pts"].cummax()
    trades_df["drawdown_pts"] = trades_df["cum_pnl_pts"] - trades_df["peak_pnl"]

    streak = 0
    max_streak = 0
    for out_val in trades_df["outcome"]:
        if out_val == "LOSS":
            streak += 1
            max_streak = max(max_streak, streak)
        else:
            streak = 0

    wins = (trades_df["outcome"] == "WIN").sum()
    summary = {
        "total_trades": int(len(trades_df)),
        "win_rate_pct": round((wins / len(trades_df)) * 100, 2),
        "net_pnl_pts": round(float(trades_df["cum_pnl_pts"].iloc[-1]), 2),
        "max_drawdown_pts": round(float(abs(trades_df["drawdown_pts"].min())), 2),
        "max_losing_streak": int(max_streak),
    }
    return trades_df, summary, debug_counts
