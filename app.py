import numpy as np
import pandas as pd


def fetch_btc_ohlcv(days: int = 180, interval: str = "15m") -> pd.DataFrame:
    """
    Binance public klines endpoint mathi BTC/USDT historical data fetch kare che.
    """
    import requests

    limit_per_call = 1000
    interval_minutes = {
        "1m": 1,
        "3m": 3,
        "5m": 5,
        "15m": 15,
        "1h": 60,
        "4h": 240,
    }
    mins = interval_minutes.get(interval, 15)
    total_candles_needed = int((days * 24 * 60) / mins)

    url = "https://api.binance.com/api/v3/klines"
    all_rows = []
    end_time = None

    while len(all_rows) < total_candles_needed:
        params = {
            "symbol": "BTCUSDT",
            "interval": interval,
            "limit": limit_per_call,
        }
        if end_time is not None:
            params["endTime"] = end_time

        resp = requests.get(url, params=params, timeout=15)
        resp.raise_for_status()
        data = resp.json()
        if not data:
            break

        all_rows = data + all_rows
        end_time = data[0][0] - 1

        if len(data) < limit_per_call:
            break

    if not all_rows:
        raise RuntimeError("Data fetch thayu nathi.")

    cols = [
        "open_time", "open", "high", "low", "close", "volume",
        "close_time", "quote_vol", "trades", "tb_base", "tb_quote", "ignore"
    ]
    df = pd.DataFrame(all_rows[-total_candles_needed:], columns=cols)
    df["timestamp"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    for c in ["open", "high", "low", "close", "volume"]:
        df[c] = df[c].astype(float)

    df = df[["timestamp", "open", "high", "low", "close", "volume"]].drop_duplicates("timestamp")
    df = df.sort_values("timestamp").reset_index(drop=True)
    return df


def add_smc_features(df: pd.DataFrame, swing_lookback: int = 5) -> pd.DataFrame:
    """
    SMC features calculate kare che:
    - Swing High / Swing Low
    - BOS (Break of Structure) & CHoCH (Change of Character)
    - Bullish / Bearish FVG (3-candle imbalance)
    - Liquidity Sweep (wick sweep above swing high / below swing low)
    - Range Equilibrium (0.5 Fib level)
    """
    out = df.copy()

    # Swing points (left & right window)
    win = swing_lookback * 2 + 1
    out["swing_high"] = out["high"].rolling(win, center=True).max()
    out["swing_low"] = out["low"].rolling(win, center=True).min()

    # Last confirmed swing high / low up to previous bar
    out["last_swing_high"] = out["swing_high"].ffill().shift(1)
    out["last_swing_low"] = out["swing_low"].ffill().shift(1)

    # Trend bias using 200 EMA + structure
    out["ema_200"] = out["close"].ewm(span=200, adjust=False).mean()

    # BOS & CHoCH signals
    out["bull_bos"] = (out["close"] > out["last_swing_high"]) & (out["close"].shift(1) <= out["last_swing_high"])
    out["bear_bos"] = (out["close"] < out["last_swing_low"]) & (out["close"].shift(1) >= out["last_swing_low"])

    # Liquidity sweep: wick breaks level, candle closes back inside
    out["bull_sweep"] = (out["low"] < out["last_swing_low"]) & (out["close"] > out["last_swing_low"])
    out["bear_sweep"] = (out["high"] > out["last_swing_high"]) & (out["close"] < out["last_swing_high"])

    # 3-candle Fair Value Gap (FVG)
    # Bullish FVG: candle[i-2].high < candle[i].low
    out["bull_fvg_top"] = np.where(out["high"].shift(2) < out["low"], out["low"], np.nan)
    out["bull_fvg_bot"] = np.where(out["high"].shift(2) < out["low"], out["high"].shift(2), np.nan)

    # Bearish FVG: candle[i-2].low > candle[i].high
    out["bear_fvg_top"] = np.where(out["low"].shift(2) > out["high"], out["low"].shift(2), np.nan)
    out["bear_fvg_bot"] = np.where(out["low"].shift(2) > out["high"], out["high"], np.nan)

    out["bull_fvg_top"] = pd.Series(out["bull_fvg_top"]).ffill()
    out["bull_fvg_bot"] = pd.Series(out["bull_fvg_bot"]).ffill()
    out["bear_fvg_top"] = pd.Series(out["bear_fvg_top"]).ffill()
    out["bear_fvg_bot"] = pd.Series(out["bear_fvg_bot"]).ffill()

    # Range & 0.5 Equilibrium (Discount < 0.5 < Premium)
    range_high = out["high"].rolling(40).max()
    range_low = out["low"].rolling(40).min()
    out["eq_05"] = range_low + 0.5 * (range_high - range_low)

    return out


def run_smc_backtest(
    df: pd.DataFrame,
    rr_ratio: float = 2.5,
    sl_points: float = 400.0,
    fee_rate: float = 0.0005,       # 0.05% per side
    slippage_points: float = 10.0, # slippage in BTC points
    max_daily_sl: int = 4,         # daily stop-loss cap
    skip_weekends: bool = True,
) -> tuple[pd.DataFrame, dict]:
    """
    SMC setup backtest kare che:
    Long condition:
      - Close > EMA 200
      - Bullish FVG exist + price discount zone ma (close <= eq_05)
      - Bullish sweep athva bull_bos recent ma thayu hoy
    Short condition:
      - Close < EMA 200
      - Bearish FVG exist + price premium zone ma (close >= eq_05)
      - Bearish sweep athva bear_bos recent ma thayu hoy
    """
    data = add_smc_features(df)
    trades = []

    in_position = None  # dict with side, entry, sl, tp, entry_time
    daily_sl_count = {}

    for i in range(50, len(data)):
        row = data.iloc[i]
        ts = row["timestamp"]
        day_key = ts.strftime("%Y-%m-%d")
        is_weekend = ts.weekday() >= 5  # Saturday=5, Sunday=6

        if skip_weekends and is_weekend:
            continue

        # Manage open position first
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

                trades.append({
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
                })
                in_position = None
            continue

        # Check daily SL cap before opening new trade
        if daily_sl_count.get(day_key, 0) >= max_daily_sl:
            continue

        recent_win = data.iloc[max(0, i - 5):i + 1]
        has_bull_trigger = bool(recent_win["bull_sweep"].any() or recent_win["bull_bos"].any())
        has_bear_trigger = bool(recent_win["bear_sweep"].any() or recent_win["bear_bos"].any())

        # LONG SMC setup
        in_bull_fvg = (
            pd.notna(row["bull_fvg_bot"])
            and pd.notna(row["bull_fvg_top"])
            and (row["low"] <= row["bull_fvg_top"])
            and (row["close"] >= row["bull_fvg_bot"])
        )
        if (
            row["close"] > row["ema_200"]
            and pd.notna(row["eq_05"])
            and row["close"] <= row["eq_05"]
            and in_bull_fvg
            and has_bull_trigger
        ):
            entry_price = row["close"] + slippage_points
            sl_price = entry_price - sl_points
            tp_price = entry_price + (sl_points * rr_ratio)
            in_position = {
                "side": "LONG",
                "entry": entry_price,
                "sl": sl_price,
                "tp": tp_price,
                "entry_time": ts,
            }

        # SHORT SMC setup
        elif (
            row["close"] < row["ema_200"]
            and pd.notna(row["eq_05"])
            and row["close"] >= row["eq_05"]
        ):
            in_bear_fvg = (
                pd.notna(row["bear_fvg_bot"])
                and pd.notna(row["bear_fvg_top"])
                and (row["high"] >= row["bear_fvg_bot"])
                and (row["close"] <= row["bear_fvg_top"])
            )
            if in_bear_fvg and has_bear_trigger:
                entry_price = row["close"] - slippage_points
                sl_price = entry_price + sl_points
                tp_price = entry_price - (sl_points * rr_ratio)
                in_position = {
                    "side": "SHORT",
                    "entry": entry_price,
                    "sl": sl_price,
                    "tp": tp_price,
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
        }

    trades_df["cum_pnl_pts"] = trades_df["net_pnl_pts"].cumsum()
    trades_df["peak_pnl"] = trades_df["cum_pnl_pts"].cummax()
    trades_df["drawdown_pts"] = trades_df["cum_pnl_pts"] - trades_df["peak_pnl"]

    # Consecutive losing streak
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
    return trades_df, summary


if __name__ == "__main__":
    df_btc = fetch_btc_ohlcv(days=90, interval="15m")
    t_df, stats = run_smc_backtest(df_btc)
    print("SMC Backtest Summary:", stats)
    if not t_df.empty:
        print(t_df.tail(10).to_string(index=False))