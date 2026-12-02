import numpy as np
import pandas as pd
import requests
import streamlit as st

st.set_page_config(page_title="BTC SMC & Sweep Backtester", layout="wide")
st.title("BTC SMC, Liquidity Sweep & Order Block Backtester")


def _to_df(rows: list[dict], limit_candles: int) -> pd.DataFrame:
    if not rows:
        raise RuntimeError("No candles returned from API.")
    df = pd.DataFrame(rows[-limit_candles:])
    df["timestamp"] = pd.to_datetime(df["timestamp_ms"], unit="ms", utc=True)
    for c in ["open", "high", "low", "close", "volume"]:
        df[c] = df[c].astype(float)
    df = (
        df[["timestamp", "open", "high", "low", "close", "volume"]]
        .drop_duplicates("timestamp")
        .sort_values("timestamp")
        .reset_index(drop=True)
    )
    return df


def fetch_from_binance(base_url: str, symbol: str, interval: str, total_needed: int) -> pd.DataFrame:
    all_rows = []
    end_time = None
    limit_per_call = 1000
    max_calls = 60

    for _ in range(max_calls):
        if len(all_rows) >= total_needed:
            break
        params = {"symbol": symbol, "interval": interval, "limit": limit_per_call}
        if end_time is not None:
            params["endTime"] = end_time

        resp = requests.get(f"{base_url}/api/v3/klines", params=params, timeout=15)
        resp.raise_for_status()
        data = resp.json()
        if not data:
            break

        batch = [
            {
                "timestamp_ms": r[0],
                "open": r[1],
                "high": r[2],
                "low": r[3],
                "close": r[4],
                "volume": r[5],
            }
            for r in data
        ]
        all_rows = batch + all_rows
        end_time = data[0][0] - 1

        if len(data) < limit_per_call:
            break

    return _to_df(all_rows, total_needed)


def fetch_from_bybit(interval: str, total_needed: int) -> pd.DataFrame:
    bybit_map = {"1m": "1", "3m": "3", "5m": "5", "15m": "15", "1h": "60", "4h": "240"}
    iv = bybit_map.get(interval, "15")
    all_rows = []
    end_ms = None
    max_calls = 60

    for _ in range(max_calls):
        if len(all_rows) >= total_needed:
            break
        params = {"category": "linear", "symbol": "BTCUSDT", "interval": iv, "limit": 1000}
        if end_ms is not None:
            params["end"] = end_ms

        resp = requests.get("https://api.bybit.com/v5/market/kline", params=params, timeout=15)
        resp.raise_for_status()
        payload = resp.json()
        rows = payload.get("result", {}).get("list", [])
        if not rows:
            break

        rows_sorted = list(reversed(rows))
        batch = [
            {
                "timestamp_ms": int(r[0]),
                "open": r[1],
                "high": r[2],
                "low": r[3],
                "close": r[4],
                "volume": r[5],
            }
            for r in rows_sorted
        ]
        all_rows = batch + all_rows
        end_ms = int(rows_sorted[0][0]) - 1

        if len(rows) < 1000:
            break

    return _to_df(all_rows, total_needed)


@st.cache_data(ttl=300, show_spinner=False)
def fetch_btc_ohlcv(days: int = 90, interval: str = "15m") -> tuple[pd.DataFrame, str]:
    interval_minutes = {"1m": 1, "3m": 3, "5m": 5, "15m": 15, "1h": 60, "4h": 240}
    mins = interval_minutes.get(interval, 15)
    total_needed = max(300, int((days * 24 * 60) / mins))

    errors = []
    for label, fn in [
        ("Binance Global", lambda: fetch_from_binance("https://api.binance.com", "BTCUSDT", interval, total_needed)),
        ("Binance US", lambda: fetch_from_binance("https://api.binance.us", "BTCUSD", interval, total_needed)),
        ("Bybit Linear", lambda: fetch_from_bybit(interval, total_needed)),
    ]:
        try:
            df = fn()
            if not df.empty:
                return df, label
        except Exception as exc:
            errors.append(f"{label}: {exc}")

    raise RuntimeError("All data sources failed -> " + " | ".join(errors))


def add_smc_features(df: pd.DataFrame, swing_lookback: int = 5, zone_max_age: int = 40) -> pd.DataFrame:
    out = df.copy()

    out["prev_swing_high"] = out["high"].rolling(swing_lookback).max().shift(1)
    out["prev_swing_low"] = out["low"].rolling(swing_lookback).min().shift(1)
    out["ema_200"] = out["close"].ewm(span=200, adjust=False).mean()

    out["bull_bos"] = (out["close"] > out["prev_swing_high"]) & (out["close"].shift(1) <= out["prev_swing_high"])
    out["bear_bos"] = (out["close"] < out["prev_swing_low"]) & (out["close"].shift(1) >= out["prev_swing_low"])

    out["bull_sweep"] = (out["low"] < out["prev_swing_low"]) & (out["close"] > out["prev_swing_low"])
    out["bear_sweep"] = (out["high"] > out["prev_swing_high"]) & (out["close"] < out["prev_swing_high"])

    bull_ob_hi = np.where(out["bull_bos"], np.maximum(out["open"].shift(1), out["close"].shift(1)), np.nan)
    bull_ob_lo = np.where(out["bull_bos"], out["low"].shift(1), np.nan)
    bear_ob_hi = np.where(out["bear_bos"], out["high"].shift(1), np.nan)
    bear_ob_lo = np.where(out["bear_bos"], np.minimum(out["open"].shift(1), out["close"].shift(1)), np.nan)

    out["bull_ob_top"] = pd.Series(bull_ob_hi, index=out.index).ffill(limit=zone_max_age)
    out["bull_ob_bot"] = pd.Series(bull_ob_lo, index=out.index).ffill(limit=zone_max_age)
    out["bear_ob_top"] = pd.Series(bear_ob_hi, index=out.index).ffill(limit=zone_max_age)
    out["bear_ob_bot"] = pd.Series(bear_ob_lo, index=out.index).ffill(limit=zone_max_age)

    out["bull_fvg_top"] = pd.Series(
        np.where(out["high"].shift(2) < out["low"], out["low"], np.nan), index=out.index
    ).ffill(limit=zone_max_age)
    out["bull_fvg_bot"] = pd.Series(
        np.where(out["high"].shift(2) < out["low"], out["high"].shift(2), np.nan), index=out.index
    ).ffill(limit=zone_max_age)

    out["bear_fvg_top"] = pd.Series(
        np.where(out["low"].shift(2) > out["high"], out["low"].shift(2), np.nan), index=out.index
    ).ffill(limit=zone_max_age)
    out["bear_fvg_bot"] = pd.Series(
        np.where(out["low"].shift(2) > out["high"], out["high"], np.nan), index=out.index
    ).ffill(limit=zone_max_age)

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


def run_backtest(
    df: pd.DataFrame,
    strategy_mode: str = "sweep_reclaim",
    rr_ratio: float = 2.0,
    sl_points: float = 250.0,
    fee_rate: float = 0.0005,
    slippage_points: float = 10.0,
    max_daily_sl: int = 4,
    skip_weekends: bool = True,
    swing_lookback: int = 5,
    zone_max_age: int = 40,
    buffer_pts: float = 35.0,
    structure_lookback: int = 15,
    ob_mode: str = "ob_or_fvg",
    use_ema200: bool = False,
    use_eq05: bool = False,
) -> tuple[pd.DataFrame, dict, dict]:
    data = add_smc_features(df, swing_lookback=swing_lookback, zone_max_age=zone_max_age)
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

        ema_bull_ok = (pd.notna(row["ema_200"]) and row["close"] > row["ema_200"]) if use_ema200 else True
        ema_bear_ok = (pd.notna(row["ema_200"]) and row["close"] < row["ema_200"]) if use_ema200 else True
        eq_bull_ok = (pd.notna(row["eq_05"]) and row["close"] <= row["eq_05"]) if use_eq05 else True
        eq_bear_ok = (pd.notna(row["eq_05"]) and row["close"] >= row["eq_05"]) if use_eq05 else True

        if strategy_mode == "sweep_reclaim":
            bull_entry_ok = bool(row["bull_sweep"])
            bear_entry_ok = bool(row["bear_sweep"])
        else:
            win_slice = data.iloc[max(0, i - structure_lookback) : i]
            bull_struct_ok = bool(win_slice["bull_sweep"].any() or win_slice["bull_bos"].any())
            bear_struct_ok = bool(win_slice["bear_sweep"].any() or win_slice["bear_bos"].any())

            bull_ob_hit = _zone_retested(row["low"], row["high"], row["bull_ob_bot"], row["bull_ob_top"], buffer_pts)
            bear_ob_hit = _zone_retested(row["low"], row["high"], row["bear_ob_bot"], row["bear_ob_top"], buffer_pts)
            bull_fvg_hit = _zone_retested(row["low"], row["high"], row["bull_fvg_bot"], row["bull_fvg_top"], buffer_pts)
            bear_fvg_hit = _zone_retested(row["low"], row["high"], row["bear_fvg_bot"], row["bear_fvg_top"], buffer_pts)

            if ob_mode == "require_ob":
                bull_poi_ok = bull_ob_hit
                bear_poi_ok = bear_ob_hit
            elif ob_mode == "ob_or_fvg":
                bull_poi_ok = bull_ob_hit or bull_fvg_hit
                bear_poi_ok = bear_ob_hit or bear_fvg_hit
            else:
                bull_poi_ok = bull_fvg_hit
                bear_poi_ok = bear_fvg_hit

            bull_entry_ok = bull_struct_ok and bull_poi_ok
            bear_entry_ok = bear_struct_ok and bear_poi_ok

        if bull_entry_ok and ema_bull_ok and eq_bull_ok:
            entry_price = row["close"] + slippage_points
            in_position = {
                "side": "LONG",
                "entry": entry_price,
                "sl": entry_price - sl_points,
                "tp": entry_price + (sl_points * rr_ratio),
                "entry_time": ts,
            }
        elif bear_entry_ok and ema_bear_ok and eq_bear_ok:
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


with st.sidebar:
    st.header("Data & Strategy")
    days = st.slider("Lookback Days", 15, 365, 90, step=15)
    interval = st.selectbox("Timeframe", ["5m", "15m", "1h"], index=1)
    strategy_mode = st.selectbox(
        "Entry Model",
        options=["sweep_reclaim", "smc_ob"],
        format_func=lambda x: {
            "sweep_reclaim": "Prev High/Low Sweep & Reclaim",
            "smc_ob": "SMC BOS/Sweep + OB/FVG Retest",
        }[x],
        index=0,
    )

    st.header("Structure & OB Settings")
    swing_lookback = st.slider("Swing Lookback Bars", min_value=2, max_value=15, value=5, step=1)
    ob_mode = st.selectbox(
        "OB / FVG Mode (SMC OB mode)",
        options=["ob_or_fvg", "require_ob", "off"],
        format_func=lambda x: {
            "ob_or_fvg": "OB or FVG",
            "require_ob": "Require OB Retest Only",
            "off": "FVG Only (OB Off)",
        }[x],
        index=0,
    )
    zone_max_age = st.slider("OB / FVG Max Age (Bars)", min_value=10, max_value=100, value=40, step=5)
    buffer_pts = st.number_input("Zone Buffer (Points)", min_value=0.0, max_value=300.0, value=35.0, step=5.0)
    structure_lookback = st.slider("BOS / Sweep Window (Bars)", min_value=3, max_value=30, value=15, step=1)

    st.subheader("Optional Filters")
    use_ema200 = st.checkbox("200 EMA Trend Filter", value=False)
    use_eq05 = st.checkbox("0.5 Discount/Premium Filter", value=False)

    st.header("Risk & Friction")
    sl_points = st.number_input("Stop Loss (BTC Points)", min_value=50.0, max_value=2500.0, value=250.0, step=25.0)
    rr_ratio = st.number_input("Risk : Reward Ratio", min_value=1.0, max_value=5.0, value=2.0, step=0.25)
    fee_pct = st.number_input("Fee per side (%)", min_value=0.0, max_value=0.5, value=0.05, step=0.01)
    slippage_pts = st.number_input("Slippage (Points)", min_value=0.0, max_value=200.0, value=10.0, step=5.0)
    max_daily_sl = st.number_input("Max Daily SL Cap", min_value=1, max_value=10, value=4, step=1)
    skip_weekends = st.checkbox("Skip Weekends (Sat/Sun)", value=True)

col_btn1, col_btn2 = st.columns([1, 2])
with col_btn1:
    run_btn = st.button("Run Backtest", type="primary", use_container_width=True)
with col_btn2:
    auto_run = st.checkbox("Auto-run on load", value=True)

if run_btn or auto_run:
    try:
        with st.spinner(f"Fetching {interval} BTC data & running backtest..."):
            df_ohlc, source_used = fetch_btc_ohlcv(days=int(days), interval=interval)
            trades_df, summary, dbg = run_backtest(
                df_ohlc,
                strategy_mode=str(strategy_mode),
                rr_ratio=float(rr_ratio),
                sl_points=float(sl_points),
                fee_rate=float(fee_pct) / 100.0,
                slippage_points=float(slippage_pts),
                max_daily_sl=int(max_daily_sl),
                skip_weekends=bool(skip_weekends),
                swing_lookback=int(swing_lookback),
                zone_max_age=int(zone_max_age),
                buffer_pts=float(buffer_pts),
                structure_lookback=int(structure_lookback),
                ob_mode=str(ob_mode),
                use_ema200=bool(use_ema200),
                use_eq05=bool(use_eq05),
            )

        st.caption(
            f"Source: {source_used} | Timeframe: {interval} | Candles: {len(df_ohlc)} | "
            f"Bull BOS: {dbg['bull_bos']} | Bear BOS: {dbg['bear_bos']} | "
            f"Bull Sweep: {dbg['bull_sweep']} | Bear Sweep: {dbg['bear_sweep']}"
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
            st.warning("No trades triggered with current filters. Adjust lookback, buffer, or OB mode.")
    except Exception as e:
        st.error(f"Error: {e}")
