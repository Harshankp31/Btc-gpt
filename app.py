import time
import numpy as np
import pandas as pd
import requests
import streamlit as st

st.set_page_config(page_title="BTC Trend Breakout Backtester", layout="wide")
st.title("BTC Trend Breakout & Pullback Backtester (Up to 5 Years)")


def _to_df(rows: list[dict], limit_candles: int | None = None) -> pd.DataFrame:
    if not rows:
        raise RuntimeError("No candles returned from API.")
    df = pd.DataFrame(rows)
    df["timestamp"] = pd.to_datetime(df["timestamp_ms"], unit="ms", utc=True)
    for c in ["open", "high", "low", "close", "volume"]:
        df[c] = df[c].astype(float)
    df = (
        df[["timestamp", "open", "high", "low", "close", "volume"]]
        .drop_duplicates("timestamp")
        .sort_values("timestamp")
        .reset_index(drop=True)
    )
    if limit_candles is not None and len(df) > limit_candles:
        df = df.iloc[-limit_candles:].reset_index(drop=True)
    return df


def fetch_from_binance(
    base_url: str,
    symbol: str,
    interval: str,
    days: int,
    max_candles: int | None = None,
) -> pd.DataFrame:
    mins_map = {"5m": 5, "15m": 15, "1h": 60, "4h": 240}
    mins = mins_map.get(interval, 60)
    now_ms = int(time.time() * 1000)
    start_ms = now_ms - int(days * 24 * 60 * 60 * 1000)

    all_rows = []
    cur_start = start_ms
    max_requests = 600

    for _ in range(max_requests):
        if cur_start >= now_ms:
            break
        params = {
            "symbol": symbol,
            "interval": interval,
            "startTime": cur_start,
            "endTime": now_ms,
            "limit": 1000,
        }
        resp = requests.get(f"{base_url}/api/v3/klines", params=params, timeout=20)
        resp.raise_for_status()
        data = resp.json()
        if not data:
            break

        for r in data:
            all_rows.append(
                {
                    "timestamp_ms": r[0],
                    "open": r[1],
                    "high": r[2],
                    "low": r[3],
                    "close": r[4],
                    "volume": r[5],
                }
            )

        last_open_ms = int(data[-1][0])
        next_start = last_open_ms + (mins * 60 * 1000)
        if next_start <= cur_start or len(data) < 1000:
            break
        cur_start = next_start

        if max_candles is not None and len(all_rows) >= max_candles:
            break

    return _to_df(all_rows, limit_candles=max_candles)


def fetch_from_bybit(interval: str, days: int, max_candles: int | None = None) -> pd.DataFrame:
    bybit_map = {"5m": "5", "15m": "15", "1h": "60", "4h": "240"}
    mins_map = {"5m": 5, "15m": 15, "1h": 60, "4h": 240}
    iv = bybit_map.get(interval, "60")
    mins = mins_map.get(interval, 60)

    now_ms = int(time.time() * 1000)
    start_ms = now_ms - int(days * 24 * 60 * 60 * 1000)
    all_rows = []
    cur_start = start_ms
    max_requests = 600

    for _ in range(max_requests):
        if cur_start >= now_ms:
            break
        params = {
            "category": "linear",
            "symbol": "BTCUSDT",
            "interval": iv,
            "start": cur_start,
            "end": now_ms,
            "limit": 1000,
        }
        resp = requests.get("https://api.bybit.com/v5/market/kline", params=params, timeout=20)
        resp.raise_for_status()
        payload = resp.json()
        rows = payload.get("result", {}).get("list", [])
        if not rows:
            break

        rows_sorted = list(reversed(rows))
        for r in rows_sorted:
            all_rows.append(
                {
                    "timestamp_ms": int(r[0]),
                    "open": r[1],
                    "high": r[2],
                    "low": r[3],
                    "close": r[4],
                    "volume": r[5],
                }
            )

        last_open_ms = int(rows_sorted[-1][0])
        next_start = last_open_ms + (mins * 60 * 1000)
        if next_start <= cur_start or len(rows) < 1000:
            break
        cur_start = next_start

        if max_candles is not None and len(all_rows) >= max_candles:
            break

    return _to_df(all_rows, limit_candles=max_candles)


@st.cache_data(ttl=900, show_spinner=False)
def fetch_btc_ohlcv(days: int = 1825, interval: str = "1h", max_candles: int | None = None) -> tuple[pd.DataFrame, str]:
    errors = []
    for label, fn in [
        ("Binance Global", lambda: fetch_from_binance("https://api.binance.com", "BTCUSDT", interval, days, max_candles)),
        ("Binance US", lambda: fetch_from_binance("https://api.binance.us", "BTCUSD", interval, days, max_candles)),
        ("Bybit Linear", lambda: fetch_from_bybit(interval, days, max_candles)),
    ]:
        try:
            df = fn()
            if not df.empty:
                return df, label
        except Exception as exc:
            errors.append(f"{label}: {exc}")

    raise RuntimeError("All data sources failed -> " + " | ".join(errors))


def add_trend_features(df: pd.DataFrame, ema_len: int = 200, breakout_len: int = 20, atr_len: int = 14) -> pd.DataFrame:
    out = df.copy()
    out["ema_trend"] = out["close"].ewm(span=ema_len, adjust=False).mean()
    out["prev_high"] = out["high"].rolling(breakout_len).max().shift(1)
    out["prev_low"] = out["low"].rolling(breakout_len).min().shift(1)

    tr = pd.concat(
        [
            out["high"] - out["low"],
            (out["high"] - out["close"].shift(1)).abs(),
            (out["low"] - out["close"].shift(1)).abs(),
        ],
        axis=1,
    ).max(axis=1)
    out["atr"] = tr.ewm(span=atr_len, adjust=False).mean()

    out["bull_break"] = (out["close"] > out["prev_high"]) & (out["close"].shift(1) <= out["prev_high"])
    out["bear_break"] = (out["close"] < out["prev_low"]) & (out["close"].shift(1) >= out["prev_low"])

    # Pullback toward EMA inside trend
    out["bull_pullback"] = (out["close"] > out["ema_trend"]) & (out["low"] <= out["ema_trend"] + 0.25 * out["atr"]) & (out["close"] > out["open"])
    out["bear_pullback"] = (out["close"] < out["ema_trend"]) & (out["high"] >= out["ema_trend"] - 0.25 * out["atr"]) & (out["close"] < out["open"])
    return out


def run_trend_backtest(
    df: pd.DataFrame,
    entry_style: str = "breakout_and_pullback",
    ema_len: int = 200,
    breakout_len: int = 20,
    atr_mult_sl: float = 1.5,
    rr_ratio: float = 2.0,
    fee_rate: float = 0.0005,
    slippage_points: float = 10.0,
    max_daily_sl: int = 4,
    skip_weekends: bool = True,
) -> tuple[pd.DataFrame, dict, dict]:
    data = add_trend_features(df, ema_len=ema_len, breakout_len=breakout_len)
    trades = []
    in_position = None
    daily_sl_count: dict[str, int] = {}

    debug_counts = {
        "bull_breaks": int(data["bull_break"].sum()),
        "bear_breaks": int(data["bear_break"].sum()),
        "bull_pullbacks": int(data["bull_pullback"].sum()),
        "bear_pullbacks": int(data["bear_pullback"].sum()),
    }

    start_idx = max(ema_len, breakout_len) + 2
    for i in range(start_idx, len(data)):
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

        atr_val = float(row["atr"]) if pd.notna(row["atr"]) and row["atr"] > 0 else 250.0
        sl_dist = max(100.0, atr_val * atr_mult_sl)

        trend_long = pd.notna(row["ema_trend"]) and (row["close"] > row["ema_trend"])
        trend_short = pd.notna(row["ema_trend"]) and (row["close"] < row["ema_trend"])

        if entry_style == "breakout_only":
            long_sig = trend_long and bool(row["bull_break"])
            short_sig = trend_short and bool(row["bear_break"])
        elif entry_style == "pullback_only":
            long_sig = bool(row["bull_pullback"])
            short_sig = bool(row["bear_pullback"])
        else:
            long_sig = (trend_long and bool(row["bull_break"])) or bool(row["bull_pullback"])
            short_sig = (trend_short and bool(row["bear_break"])) or bool(row["bear_pullback"])

        if long_sig:
            entry_price = row["close"] + slippage_points
            in_position = {
                "side": "LONG",
                "entry": entry_price,
                "sl": entry_price - sl_dist,
                "tp": entry_price + (sl_dist * rr_ratio),
                "entry_time": ts,
            }
        elif short_sig:
            entry_price = row["close"] - slippage_points
            in_position = {
                "side": "SHORT",
                "entry": entry_price,
                "sl": entry_price + sl_dist,
                "tp": entry_price - (sl_dist * rr_ratio),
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


with st.sidebar:
    st.header("1. Data & Timeframe")
    days = st.slider("Lookback Days (1825 = 5 Yrs)", min_value=30, max_value=1825, value=1825, step=30)
    interval = st.selectbox("Timeframe", ["1h", "4h", "15m", "5m"], index=0)
    cap_candles = st.selectbox(
        "Candle Cap",
        options=[50000, 100000, 200000, None],
        format_func=lambda x: "All Candles" if x is None else f"Last {x:,} Candles",
        index=1,
    )

    st.header("2. Trend & Breakout Setup")
    entry_style = st.selectbox(
        "Entry Style",
        options=["breakout_and_pullback", "breakout_only", "pullback_only"],
        format_func=lambda x: {
            "breakout_and_pullback": "Breakout + EMA Pullback",
            "breakout_only": "Trend Breakout Only",
            "pullback_only": "EMA Pullback Only",
        }[x],
        index=0,
    )
    ema_len = st.slider("Trend EMA Length", min_value=21, max_value=250, value=200, step=1)
    breakout_len = st.slider("Breakout Lookback (Bars)", min_value=5, max_value=60, value=20, step=5)
    atr_mult_sl = st.slider("ATR Stop-Loss Multiplier", min_value=0.8, max_value=3.5, value=1.5, step=0.1)
    rr_ratio = st.number_input("Risk : Reward Ratio", min_value=1.0, max_value=5.0, value=2.0, step=0.25)

    st.header("3. Risk & Fees")
    fee_pct = st.number_input("Fee per side (%)", min_value=0.0, max_value=0.5, value=0.05, step=0.01)
    slippage_pts = st.number_input("Slippage (Points)", min_value=0.0, max_value=200.0, value=10.0, step=5.0)
    max_daily_sl = st.number_input("Max Daily SL Cap", min_value=1, max_value=10, value=4, step=1)
    skip_weekends = st.checkbox("Skip Weekends (Sat/Sun)", value=True)

col_btn1, col_btn2 = st.columns([1, 2])
with col_btn1:
    run_btn = st.button("Run Trend Backtest", type="primary", use_container_width=True)
with col_btn2:
    auto_run = st.checkbox("Auto-run on load", value=False)

if run_btn or auto_run:
    try:
        with st.spinner("Fetching BTC data & running trend backtest..."):
            df_ohlc, source_used = fetch_btc_ohlcv(
                days=int(days),
                interval=interval,
                max_candles=cap_candles,
            )
            trades_df, summary, dbg = run_trend_backtest(
                df_ohlc,
                entry_style=str(entry_style),
                ema_len=int(ema_len),
                breakout_len=int(breakout_len),
                atr_mult_sl=float(atr_mult_sl),
                rr_ratio=float(rr_ratio),
                fee_rate=float(fee_pct) / 100.0,
                slippage_points=float(slippage_pts),
                max_daily_sl=int(max_daily_sl),
                skip_weekends=bool(skip_weekends),
            )

        start_dt = df_ohlc["timestamp"].iloc[0].strftime("%Y-%m-%d")
        end_dt = df_ohlc["timestamp"].iloc[-1].strftime("%Y-%m-%d")
        st.caption(
            f"Source: {source_used} | Range: {start_dt} to {end_dt} | TF: {interval} | "
            f"Candles: {len(df_ohlc):,} | Breaks: {dbg['bull_breaks']}L / {dbg['bear_breaks']}S | "
            f"Pullbacks: {dbg['bull_pullbacks']}L / {dbg['bear_pullbacks']}S"
        )

        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Total Trades", summary["total_trades"])
        c2.metric("Win Rate (%)", f"{summary['win_rate_pct']}%")
        c3.metric("Net PnL (Pts)", summary["net_pnl_pts"])
        c4.metric("Max Drawdown (Pts)", summary["max_drawdown_pts"])
        c5.metric("Max Losing Streak", summary["max_losing_streak"])

        if not trades_df.empty:
            st.subheader("Cumulative PnL Curve (Points)")
            st.line_chart(trades_df.set_index("exit_time")["cum_pnl_pts"])

            st.subheader("Recent Trades")
            st.dataframe(trades_df.tail(25), use_container_width=True)
        else:
            st.warning("0 trades triggered. Adjust EMA Length, Breakout Lookback, or Entry Style.")
    except Exception as e:
        st.error(f"Error: {e}")