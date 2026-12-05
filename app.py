import time
import numpy as np
import pandas as pd
import requests
import streamlit as st

st.set_page_config(page_title="BTC LuxAlgo SMC Backtester", layout="wide")
st.title("BTC LuxAlgo SMC & Liquidity Sweep Backtester (Up to 5 Years)")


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


def add_luxalgo_smc_features(
    df: pd.DataFrame,
    internal_len: int = 5,
    swing_len: int = 20,
    atr_mult: float = 2.0,
    ob_max_age: int = 35,
) -> pd.DataFrame:
    out = df.copy()

    # True Range & ATR(14) for volatility-normalized OB filtering (LuxAlgo style)
    tr = pd.concat(
        [
            out["high"] - out["low"],
            (out["high"] - out["close"].shift(1)).abs(),
            (out["low"] - out["close"].shift(1)).abs(),
        ],
        axis=1,
    ).max(axis=1)
    out["atr"] = tr.ewm(span=14, adjust=False).mean()
    out["bar_range"] = out["high"] - out["low"]
    out["valid_ob_candle"] = out["bar_range"] <= (out["atr"] * atr_mult)

    # Internal & Swing highs/lows (non-lookahead trailing windows)
    out["int_high"] = out["high"].rolling(internal_len).max().shift(1)
    out["int_low"] = out["low"].rolling(internal_len).min().shift(1)

    out["sw_high"] = out["high"].rolling(swing_len).max().shift(1)
    out["sw_low"] = out["low"].rolling(swing_len).min().shift(1)

    # Internal BOS & CHoCH tracking
    trend = 0  # 1 = bullish, -1 = bearish
    bull_bos = np.zeros(len(out), dtype=bool)
    bear_bos = np.zeros(len(out), dtype=bool)
    bull_choch = np.zeros(len(out), dtype=bool)
    bear_choch = np.zeros(len(out), dtype=bool)

    closes = out["close"].to_numpy()
    prev_closes = out["close"].shift(1).to_numpy()
    ih = out["int_high"].to_numpy()
    il = out["int_low"].to_numpy()

    for i in range(1, len(out)):
        if pd.notna(ih[i]) and closes[i] > ih[i] and prev_closes[i] <= ih[i]:
            if trend == -1:
                bull_choch[i] = True
            else:
                bull_bos[i] = True
            trend = 1
        elif pd.notna(il[i]) and closes[i] < il[i] and prev_closes[i] >= il[i]:
            if trend == 1:
                bear_choch[i] = True
            else:
                bear_bos[i] = True
            trend = -1

    out["bull_bos"] = bull_bos
    out["bear_bos"] = bear_bos
    out["bull_choch"] = bull_choch
    out["bear_choch"] = bear_choch

    # Liquidity Sweeps on Swing High / Swing Low
    out["bull_sweep"] = (out["low"] < out["sw_low"]) & (out["close"] > out["sw_low"])
    out["bear_sweep"] = (out["high"] > out["sw_high"]) & (out["close"] < out["sw_high"])

    # Order Blocks formed on valid structure shift / BOS
    bull_ob_hi = np.where((out["bull_bos"] | out["bull_choch"]) & out["valid_ob_candle"].shift(1).fillna(False), out["high"].shift(1), np.nan)
    bull_ob_lo = np.where((out["bull_bos"] | out["bull_choch"]) & out["valid_ob_candle"].shift(1).fillna(False), out["low"].shift(1), np.nan)
    bear_ob_hi = np.where((out["bear_bos"] | out["bear_choch"]) & out["valid_ob_candle"].shift(1).fillna(False), out["high"].shift(1), np.nan)
    bear_ob_lo = np.where((out["bear_bos"] | out["bear_choch"]) & out["valid_ob_candle"].shift(1).fillna(False), out["low"].shift(1), np.nan)

    out["bull_ob_top"] = pd.Series(bull_ob_hi, index=out.index).ffill(limit=ob_max_age)
    out["bull_ob_bot"] = pd.Series(bull_ob_lo, index=out.index).ffill(limit=ob_max_age)
    out["bear_ob_top"] = pd.Series(bear_ob_hi, index=out.index).ffill(limit=ob_max_age)
    out["bear_ob_bot"] = pd.Series(bear_ob_lo, index=out.index).ffill(limit=ob_max_age)

    # 0.5 Equilibrium (Discount < 0.5 < Premium)
    range_hi = out["high"].rolling(swing_len).max()
    range_lo = out["low"].rolling(swing_len).min()
    out["eq_05"] = range_lo + 0.5 * (range_hi - range_lo)
    return out


def _in_zone(row: pd.Series, bot: float, top: float, buffer_pts: float, mitigation_mode: str) -> bool:
    if pd.isna(bot) or pd.isna(top):
        return False
    z_low = min(bot, top) - buffer_pts
    z_high = max(bot, top) + buffer_pts
    if mitigation_mode == "Close":
        # Candle body/close inside or crossing zone
        return (row["close"] >= z_low) and (row["close"] <= z_high)
    # High/Low wick touch inside zone
    return (row["high"] >= z_low) and (row["low"] <= z_high)


def run_luxalgo_backtest(
    df: pd.DataFrame,
    setup_mode: str = "sweep_plus_smc",  # "sweep_only" | "sweep_plus_smc" | "choch_ob"
    internal_len: int = 5,
    swing_len: int = 20,
    atr_mult: float = 2.0,
    ob_max_age: int = 35,
    ob_buffer_pts: float = 30.0,
    mitigation_mode: str = "High/Low",
    structure_window: int = 12,
    use_eq05: bool = False,
    rr_ratio: float = 2.0,
    sl_points: float = 300.0,
    fee_rate: float = 0.0005,
    slippage_points: float = 10.0,
    max_daily_sl: int = 4,
    skip_weekends: bool = True,
) -> tuple[pd.DataFrame, dict, dict]:
    data = add_luxalgo_smc_features(
        df,
        internal_len=internal_len,
        swing_len=swing_len,
        atr_mult=atr_mult,
        ob_max_age=ob_max_age,
    )
    trades = []
    in_position = None
    daily_sl_count: dict[str, int] = {}

    debug_counts = {
        "bull_sweep": int(data["bull_sweep"].sum()),
        "bear_sweep": int(data["bear_sweep"].sum()),
        "bull_choch": int(data["bull_choch"].sum()),
        "bear_choch": int(data["bear_choch"].sum()),
        "bull_bos": int(data["bull_bos"].sum()),
        "bear_bos": int(data["bear_bos"].sum()),
    }

    start_idx = max(swing_len + 2, 25)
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

        win_slice = data.iloc[max(0, i - structure_window) : i]
        recent_bull_shift = bool(win_slice["bull_choch"].any() or win_slice["bull_bos"].any())
        recent_bear_shift = bool(win_slice["bear_choch"].any() or win_slice["bear_bos"].any())
        recent_bull_sweep = bool(win_slice["bull_sweep"].any())
        recent_bear_sweep = bool(win_slice["bear_sweep"].any())

        bull_ob_hit = _in_zone(row, row["bull_ob_bot"], row["bull_ob_top"], ob_buffer_pts, mitigation_mode)
        bear_ob_hit = _in_zone(row, row["bear_ob_bot"], row["bear_ob_top"], ob_buffer_pts, mitigation_mode)

        eq_long_ok = (pd.notna(row["eq_05"]) and row["close"] <= row["eq_05"]) if use_eq05 else True
        eq_short_ok = (pd.notna(row["eq_05"]) and row["close"] >= row["eq_05"]) if use_eq05 else True

        if setup_mode == "sweep_only":
            long_sig = bool(row["bull_sweep"])
            short_sig = bool(row["bear_sweep"])
        elif setup_mode == "choch_ob":
            long_sig = bool(recent_bull_shift and bull_ob_hit)
            short_sig = bool(recent_bear_shift and bear_ob_hit)
        else:  # "sweep_plus_smc"
            long_sig = bool((row["bull_sweep"] or (recent_bull_sweep and bull_ob_hit)) and (recent_bull_shift or row["bull_sweep"]))
            short_sig = bool((row["bear_sweep"] or (recent_bear_sweep and bear_ob_hit)) and (recent_bear_shift or row["bear_sweep"]))

        if long_sig and eq_long_ok:
            entry_price = row["close"] + slippage_points
            in_position = {
                "side": "LONG",
                "entry": entry_price,
                "sl": entry_price - sl_points,
                "tp": entry_price + (sl_points * rr_ratio),
                "entry_time": ts,
            }
        elif short_sig and eq_short_ok:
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
    st.header("1. Data & 5-Year Range")
    days = st.slider("Lookback Days (1825 = 5 Yrs)", min_value=30, max_value=1825, value=1825, step=30)
    interval = st.selectbox("Timeframe", ["1h", "4h", "15m", "5m"], index=0)
    cap_candles = st.selectbox(
        "Candle Cap",
        options=[50000, 100000, 200000, None],
        format_func=lambda x: "All Candles" if x is None else f"Last {x:,} Candles",
        index=1,
    )

    st.header("2. LuxAlgo SMC Settings")
    setup_mode = st.selectbox(
        "Entry Model",
        options=["sweep_plus_smc", "sweep_only", "choch_ob"],
        format_func=lambda x: {
            "sweep_plus_smc": "Sweep + SMC Structure/OB",
            "sweep_only": "Liquidity Sweep Only",
            "choch_ob": "CHoCH/BOS + Order Block",
        }[x],
        index=0,
    )
    internal_len = st.slider("Internal Structure Length", min_value=2, max_value=15, value=5, step=1)
    swing_len = st.slider("Swing High/Low Length", min_value=5, max_value=60, value=20, step=5)
    atr_mult = st.slider("ATR OB Filter Multiplier", min_value=1.0, max_value=4.0, value=2.0, step=0.25)
    ob_max_age = st.slider("OB Max Age (Bars)", min_value=10, max_value=100, value=35, step=5)
    ob_buffer_pts = st.number_input("OB Zone Buffer (Points)", min_value=0.0, max_value=300.0, value=30.0, step=5.0)
    mitigation_mode = st.selectbox("OB Mitigation Mode", ["High/Low", "Close"], index=0)
    structure_window = st.slider("Structure Lookback (Bars)", min_value=3, max_value=30, value=12, step=1)
    use_eq05 = st.checkbox("0.5 Discount / Premium Filter", value=False)

    st.header("3. Risk & Fees")
    sl_points = st.number_input("Stop Loss (BTC Points)", min_value=50.0, max_value=3000.0, value=300.0, step=25.0)
    rr_ratio = st.number_input("Risk : Reward Ratio", min_value=1.0, max_value=5.0, value=2.0, step=0.25)
    fee_pct = st.number_input("Fee per side (%)", min_value=0.0, max_value=0.5, value=0.05, step=0.01)
    slippage_pts = st.number_input("Slippage (Points)", min_value=0.0, max_value=200.0, value=10.0, step=5.0)
    max_daily_sl = st.number_input("Max Daily SL Cap", min_value=1, max_value=10, value=4, step=1)
    skip_weekends = st.checkbox("Skip Weekends (Sat/Sun)", value=True)

col_btn1, col_btn2 = st.columns([1, 2])
with col_btn1:
    run_btn = st.button("Run Backtest", type="primary", use_container_width=True)
with col_btn2:
    auto_run = st.checkbox("Auto-run on load", value=False)

if run_btn or auto_run:
    try:
        with st.spinner("Fetching BTC data & running LuxAlgo SMC backtest..."):
            df_ohlc, source_used = fetch_btc_ohlcv(
                days=int(days),
                interval=interval,
                max_candles=cap_candles,
            )
            trades_df, summary, dbg = run_luxalgo_backtest(
                df_ohlc,
                setup_mode=str(setup_mode),
                internal_len=int(internal_len),
                swing_len=int(swing_len),
                atr_mult=float(atr_mult),
                ob_max_age=int(ob_max_age),
                ob_buffer_pts=float(ob_buffer_pts),
                mitigation_mode=str(mitigation_mode),
                structure_window=int(structure_window),
                use_eq05=bool(use_eq05),
                rr_ratio=float(rr_ratio),
                sl_points=float(sl_points),
                fee_rate=float(fee_pct) / 100.0,
                slippage_points=float(slippage_pts),
                max_daily_sl=int(max_daily_sl),
                skip_weekends=bool(skip_weekends),
            )

        start_dt = df_ohlc["timestamp"].iloc[0].strftime("%Y-%m-%d")
        end_dt = df_ohlc["timestamp"].iloc[-1].strftime("%Y-%m-%d")
        st.caption(
            f"Source: {source_used} | Range: {start_dt} to {end_dt} | TF: {interval} | "
            f"Candles: {len(df_ohlc):,} | Sweeps: {dbg['bull_sweep']}L / {dbg['bear_sweep']}S | "
            f"CHoCH: {dbg['bull_choch']}L / {dbg['bear_choch']}S | BOS: {dbg['bull_bos']}L / {dbg['bear_bos']}S"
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
            st.warning("0 trades triggered. Adjust Swing Length, OB Buffer, or Entry Model.")
    except Exception as e:
        st.error(f"Error: {e}")