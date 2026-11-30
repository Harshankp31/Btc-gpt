import streamlit as st
import pandas as pd
import numpy as np
import requests
from datetime import datetime, timedelta
import time

st.set_page_config(page_title="ETH 30m/3m 21 EMA Backtester", layout="wide")
st.title("⚡ ETH 21 EMA Backtester (30m Trend + 3m Pattern Entry)")

# --- SIDEBAR SETTINGS ---
st.sidebar.header("⚙️ Strategy & Risk Settings")
days_back = st.sidebar.slider("3m Backtest Days", 15, 180, 60, step=15)

initial_capital = st.sidebar.number_input("Initial Capital ($)", value=1000.0)
risk_per_trade = st.sidebar.slider("Risk per Trade (%)", 0.5, 3.0, 1.0, 0.1) / 100
leverage = st.sidebar.slider("Max Leverage (x)", 1, 10, 5)

ema_len = st.sidebar.number_input("EMA Period", min_value=5, max_value=100, value=21, step=1)
min_opp_candles = st.sidebar.number_input("Min Consecutive Opposite Candles", min_value=3, max_value=10, value=3, step=1)

sl_points = st.sidebar.number_input("Stop-Loss (points)", min_value=5.0, max_value=200.0, value=20.0, step=1.0)
tp1_points = st.sidebar.number_input("Partial TP1 Target (points)", min_value=10.0, max_value=300.0, value=40.0, step=1.0)
tp2_points = st.sidebar.number_input("Final TP2 Target (points)", min_value=15.0, max_value=400.0, value=60.0, step=1.0)
partial_close_pct = st.sidebar.slider("Partial Book at TP1 (%)", 10, 90, 50, step=5) / 100

max_daily_sl = st.sidebar.number_input("Max Daily Stop-Losses", min_value=1, max_value=10, value=3, step=1)
exclude_weekends = st.sidebar.checkbox("Exclude Weekends (Sat & Sun)", value=True)

st.sidebar.header("💸 Execution Costs")
fee_pct = st.sidebar.number_input("Taker Fee (%)", min_value=0.0, max_value=0.5, value=0.05, step=0.01) / 100
slippage_pct = st.sidebar.number_input("Slippage per Side (%)", min_value=0.0, max_value=0.5, value=0.02, step=0.01) / 100
funding_pct = 0.0001  # 0.01% per 8h

# --- FETCH 3M DATA (CRYPTOCOMPARE + BINANCE FALLBACK) ---
def fetch_cc_3m(days):
    endpoint = "https://min-api.cryptocompare.com/data/v2/histominute"
    agg = 3
    sec_per_candle = agg * 60

    now_ts = int(datetime.now().timestamp())
    # Extra 2 days buffer so 30m 21 EMA is warmed up
    target_start_ts = int((datetime.now() - timedelta(days=days + 2)).timestamp())
    to_ts = now_ts

    frames = []
    batches = 0
    max_batches = 80

    while to_ts > target_start_ts and batches < max_batches:
        batches += 1
        remaining = max(1, (to_ts - target_start_ts) // sec_per_candle)
        limit = int(min(2000, remaining + 20))

        params = {
            "fsym": "ETH",
            "tsym": "USD",
            "limit": limit,
            "aggregate": agg,
            "toTs": to_ts
        }

        r = requests.get(endpoint, params=params, timeout=20)
        js = r.json()
        if js.get("Response") != "Success":
            raise RuntimeError(f"CryptoCompare 3m: {js.get('Message', 'API error')}")

        rows = js.get("Data", {}).get("Data", [])
        if not rows:
            break

        bdf = pd.DataFrame(rows)
        frames.append(bdf)

        earliest = int(bdf["time"].min())
        if earliest >= to_ts:
            break
        to_ts = earliest - sec_per_candle
        time.sleep(0.1)

    if not frames:
        raise RuntimeError("No 3m candles from CryptoCompare")

    df = pd.concat(frames, ignore_index=True)
    df = df[df["time"] >= target_start_ts].copy()
    df["timestamp"] = pd.to_datetime(df["time"], unit="s")
    df["volume"] = df["volumeto"]
    df = df[["timestamp", "open", "high", "low", "close", "volume"]].copy()
    for c in ["open", "high", "low", "close", "volume"]:
        df[c] = df[c].astype(float)

    df = df[df["close"] > 0].drop_duplicates(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    if len(df) < 100:
        raise RuntimeError(f"Insufficient 3m candles: {len(df)}")
    return df, f"CryptoCompare 3m ({batches} batches)"

def fetch_binance_3m(days):
    endpoints = [
        "https://api.binance.com/api/v3/klines",
        "https://data-api.binance.vision/api/v3/klines",
        "https://fapi.binance.com/fapi/v1/klines"
    ]
    start_ms = int((datetime.now() - timedelta(days=days + 2)).timestamp() * 1000)
    end_ms = int(datetime.now().timestamp() * 1000)

    for url in endpoints:
        all_rows = []
        cur = start_ms
        batches = 0
        ok = True

        while cur < end_ms and batches < 200:
            batches += 1
            params = {
                "symbol": "ETHUSDT",
                "interval": "3m",
                "startTime": cur,
                "endTime": end_ms,
                "limit": 1000
            }
            try:
                r = requests.get(url, params=params, timeout=15)
                res = r.json()
            except Exception:
                ok = False
                break

            if not isinstance(res, list) or len(res) == 0:
                ok = False
                break

            all_rows.extend(res)
            last_open = int(res[-1][0])
            if last_open + 1 <= cur:
                break
            cur = last_open + 1
            if len(res) < 1000:
                break
            time.sleep(0.08)

        if ok and len(all_rows) >= 100:
            df = pd.DataFrame(all_rows, columns=[
                "open_time", "open", "high", "low", "close", "volume",
                "close_time", "quote_vol", "trades", "taker_base", "taker_quote", "ignore"
            ])
            df["timestamp"] = pd.to_datetime(df["open_time"], unit="ms")
            for c in ["open", "high", "low", "close", "volume"]:
                df[c] = df[c].astype(float)
            df = df[["timestamp", "open", "high", "low", "close", "volume"]]
            df = df[df["close"] > 0].drop_duplicates(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
            if len(df) >= 100:
                return df, f"Binance 3m ({url.split('/')[2]}, {batches} batches)"

    raise RuntimeError("Binance 3m klines unavailable")

@st.cache_data(ttl=1800, show_spinner=False)
def get_eth_3m_data(days):
    errs = []
    for fn in [lambda: fetch_cc_3m(days), lambda: fetch_binance_3m(days)]:
        try:
            return fn(), None
        except Exception as e:
            errs.append(str(e))
    return (pd.DataFrame(), ""), " | ".join(errs)

# --- BUILD 30M TREND + 3M INDICATORS ---
def prepare_mtf_data(df_3m, ema_period, requested_days):
    df_3m = df_3m.copy()
    df_3m["ema21_3m"] = df_3m["close"].ewm(span=ema_period, adjust=False).mean()
    df_3m["is_green"] = df_3m["close"] > df_3m["open"]
    df_3m["is_red"] = df_3m["close"] < df_3m["open"]

    # Resample to 30m for Rule 2 trend check
    df_30m = (
        df_3m.set_index("timestamp")
        .resample("30min")
        .agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
        .dropna(subset=["close"])
        .reset_index()
    )
    df_30m["ema21_30m"] = df_30m["close"].ewm(span=ema_period, adjust=False).mean()
    df_30m["trend_30m"] = np.where(
        df_30m["close"] > df_30m["ema21_30m"], "UP",
        np.where(df_30m["close"] < df_30m["ema21_30m"], "DOWN", "FLAT")
    )

    # Map each 3m candle to its latest completed 30m bucket
    df_3m["bucket_30m"] = df_3m["timestamp"].dt.floor("30min")
    trend_map = df_30m.set_index("timestamp")[["ema21_30m", "trend_30m"]].shift(1)

    df_3m = pd.merge(df_3m, trend_map, left_on="bucket_30m", right_index=True, how="left")

    cutoff = df_3m["timestamp"].max() - timedelta(days=requested_days)
    df_3m = df_3m[df_3m["timestamp"] >= cutoff].reset_index(drop=True)
    return df_3m

# --- DETECT SETUP & CROSSOVER ENTRY ---
def detect_pattern_trigger_level(window_df, trend_dir, min_opp):
    """
    Uptrend (LONG):
      - Candles went below 21 EMA (3m)
      - Pattern: 1 green candle followed by >= min_opp consecutive red candles
      - Breakout level = max(first_green_candle.high, second_red_candle.high)

    Downtrend (SHORT):
      - Candles went above 21 EMA (3m)
      - Pattern: 1 red candle followed by >= min_opp consecutive green candles
      - Breakdown level = min(first_red_candle.low, second_green_candle.low)
    """
    n = len(window_df)
    if n < 1 + min_opp:
        return None

    if trend_dir == "UP":
        # Scan backwards for streak of >= min_opp consecutive red candles
        red_end = n - 1
        if not window_df.iloc[red_end]["is_red"]:
            return None

        red_start = red_end
        while red_start - 1 >= 0 and window_df.iloc[red_start - 1]["is_red"]:
            red_start -= 1

        red_count = red_end - red_start + 1
        if red_count < min_opp:
            return None

        green_idx = red_start - 1
        if green_idx < 0 or not window_df.iloc[green_idx]["is_green"]:
            return None

        first_red_idx = red_start
        second_red_idx = red_start + 1
        if second_red_idx > red_end:
            return None

        pattern_slice = window_df.iloc[green_idx : red_end + 1]
        went_below_ema = (pattern_slice["low"] < pattern_slice["ema21_3m"]).any() or (pattern_slice["close"] < pattern_slice["ema21_3m"]).any()
        if not went_below_ema:
            return None

        trigger_high = max(float(window_df.iloc[green_idx]["high"]), float(window_df.iloc[second_red_idx]["high"]))
        return ("LONG", trigger_high)

    elif trend_dir == "DOWN":
        # Scan backwards for streak of >= min_opp consecutive green candles
        green_end = n - 1
        if not window_df.iloc[green_end]["is_green"]:
            return None

        green_start = green_end
        while green_start - 1 >= 0 and window_df.iloc[green_start - 1]["is_green"]:
            green_start -= 1

        green_count = green_end - green_start + 1
        if green_count < min_opp:
            return None

        red_idx = green_start - 1
        if red_idx < 0 or not window_df.iloc[red_idx]["is_red"]:
            return None

        first_green_idx = green_start
        second_green_idx = green_start + 1
        if second_green_idx > green_end:
            return None

        pattern_slice = window_df.iloc[red_idx : green_end + 1]
        went_above_ema = (pattern_slice["high"] > pattern_slice["ema21_3m"]).any() or (pattern_slice["close"] > pattern_slice["ema21_3m"]).any()
        if not went_above_ema:
            return None

        trigger_low = min(float(window_df.iloc[red_idx]["low"]), float(window_df.iloc[second_green_idx]["low"]))
        return ("SHORT", trigger_low)

    return None

# --- BACKTEST ENGINE ---
def run_custom_eth_backtest(df):
    capital = initial_capital
    in_position = False
    pos_type = None
    entry_price = 0.0
    sl_price = 0.0
    tp1_price = 0.0
    tp2_price = 0.0
    total_qty = 0.0
    rem_qty = 0.0
    tp1_hit = False
    entry_time = None

    realized_gross = 0.0
    realized_fees = 0.0
    realized_slip = 0.0

    pending_side = None
    pending_level = None
    pending_expire_idx = -1

    current_day = None
    daily_sl_count = 0
    trades = []
    equity_curve = []

    lookback_window = 15

    for i in range(lookback_window, len(df)):
        row = df.iloc[i]
        ts = row["timestamp"]
        day = ts.date()

        if day != current_day:
            current_day = day
            daily_sl_count = 0

        equity_curve.append({"timestamp": ts, "equity": capital})

        if in_position:
            if not tp1_hit:
                tp1_ok = (row["high"] >= tp1_price) if pos_type == "LONG" else (row["low"] <= tp1_price)
                if tp1_ok:
                    p_qty = total_qty * partial_close_pct
                    raw_p = tp1_price
                    p_ex = raw_p * (1 - slippage_pct) if pos_type == "LONG" else raw_p * (1 + slippage_pct)
                    p_gr = (p_ex - entry_price) * p_qty if pos_type == "LONG" else (entry_price - p_ex) * p_qty
                    p_sl = abs(raw_p - p_ex) * p_qty
                    p_fe = (entry_price + p_ex) * p_qty * fee_pct

                    realized_gross += p_gr
                    realized_slip += p_sl
                    realized_fees += p_fe
                    rem_qty = max(0.0, total_qty - p_qty)
                    tp1_hit = True
                    sl_price = entry_price

            exit_reason = None
            raw_exit = 0.0
            exit_price = 0.0

            if pos_type == "LONG":
                if row["high"] >= tp2_price:
                    exit_reason, raw_exit = "TP2", tp2_price
                    exit_price = raw_exit * (1 - slippage_pct)
                elif row["low"] <= sl_price:
                    exit_reason, raw_exit = ("BE" if tp1_hit else "SL"), sl_price
                    exit_price = raw_exit * (1 - slippage_pct)
            else:
                if row["low"] <= tp2_price:
                    exit_reason, raw_exit = "TP2", tp2_price
                    exit_price = raw_exit * (1 + slippage_pct)
                elif row["high"] >= sl_price:
                    exit_reason, raw_exit = ("BE" if tp1_hit else "SL"), sl_price
                    exit_price = raw_exit * (1 + slippage_pct)

            if exit_reason and rem_qty > 0:
                rem_gr = (exit_price - entry_price) * rem_qty if pos_type == "LONG" else (entry_price - exit_price) * rem_qty
                rem_sl = abs(raw_exit - exit_price) * rem_qty
                rem_fe = (entry_price + exit_price) * rem_qty * fee_pct

                tot_gr = realized_gross + rem_gr
                tot_sl = realized_slip + rem_sl
                tot_fe = realized_fees + rem_fe

                hrs = max(0.0, (ts - entry_time).total_seconds() / 3600)
                fund = (entry_price * total_qty) * funding_pct * int(hrs // 8)
                net_pnl = tot_gr - tot_fe - fund

                capital = max(0.0, capital + net_pnl)
                in_position = False

                if exit_reason == "SL":
                    daily_sl_count += 1

                label = "PARTIAL+TP2" if (tp1_hit and exit_reason == "TP2") else ("PARTIAL+BE" if tp1_hit else exit_reason)

                trades.append({
                    "Entry Time": entry_time,
                    "Exit Time": ts,
                    "Day": ts.strftime("%a"),
                    "Side": pos_type,
                    "Entry": round(entry_price, 2),
                    "Exit": round(exit_price, 2),
                    "Outcome": label,
                    "Fees ($)": round(tot_fe, 2),
                    "Slippage ($)": round(tot_sl, 2),
                    "Funding ($)": round(fund, 2),
                    "Net PnL ($)": round(net_pnl, 2),
                    "Balance ($)": round(capital, 2)
                })
                continue

        weekend_blocked = exclude_weekends and (ts.weekday() in [5, 6])
        sl_blocked = daily_sl_count >= max_daily_sl

        if weekend_blocked or sl_blocked or capital <= 5:
            pending_side = None
            continue

        # Check if pending breakout/breakdown level is crossed on current candle
        if pending_side is not None and i <= pending_expire_idx:
            crossed = False
            raw_fill = pending_level

            if pending_side == "LONG" and row["high"] >= pending_level:
                crossed = True
                raw_fill = max(pending_level, float(row["open"]))
            elif pending_side == "SHORT" and row["low"] <= pending_level:
                crossed = True
                raw_fill = min(pending_level, float(row["open"]))

            if crossed:
                risk_amt = capital * risk_per_trade
                raw_qty = risk_amt / sl_points
                max_qty = (capital * leverage) / raw_fill
                qty = min(raw_qty, max_qty)

                if qty > 0:
                    pos_type = pending_side
                    if pos_type == "LONG":
                        entry_price = raw_fill * (1 + slippage_pct)
                        sl_price = entry_price - sl_points
                        tp1_price = entry_price + tp1_points
                        tp2_price = entry_price + tp2_points
                    else:
                        entry_price = raw_fill * (1 - slippage_pct)
                        sl_price = entry_price + sl_points
                        tp1_price = entry_price - tp1_points
                        tp2_price = entry_price - tp2_points

                    total_qty = qty
                    rem_qty = qty
                    tp1_hit = False
                    realized_gross = 0.0
                    realized_fees = abs(entry_price - raw_fill) * qty
                    realized_slip = abs(entry_price - raw_fill) * qty
                    in_position = True
                    entry_time = ts
                    pending_side = None
                    continue

        elif i > pending_expire_idx:
            pending_side = None

        # Evaluate completed candles up to i-1 for pattern setup
        trend_30m = row["trend_30m"]
        if trend_30m in ["UP", "DOWN"]:
            win_df = df.iloc[i - lookback_window : i]
            res = detect_pattern_trigger_level(win_df, trend_30m, int(min_opp_candles))
            if res is not None:
                pending_side, pending_level = res
                pending_expire_idx = i + 8

    return pd.DataFrame(trades), pd.DataFrame(equity_curve), capital

# --- RUN BUTTON ---
if st.button("🚀 Run Custom ETH 30m/3m Backtest"):
    with st.spinner("Fetching ETH 3m data & evaluating 30m trend + 3m pattern..."):
        (df_raw, src_info), err = get_eth_3m_data(days_back)

        if df_raw.empty:
            st.error(f"Data fetch error: {err}")
        else:
            df_mtf = prepare_mtf_data(df_raw, int(ema_len), days_back)
            st.success(f"Source: {src_info} | 3m Candles: {len(df_mtf)} | {ema_len} EMA | SL: {sl_points} pts | TP1/TP2: {tp1_points}/{tp2_points} pts")

            trades_df, eq_df, final_cap = run_custom_eth_backtest(df_mtf)

            if not trades_df.empty:
                tot_t = len(trades_df)
                wins = len(trades_df[trades_df["Net PnL ($)"] > 0])
                win_rate = (wins / tot_t) * 100
                net_pnl = final_cap - initial_capital

                tot_fees = trades_df["Fees ($)"].sum()
                tot_slip = trades_df["Slippage ($)"].sum()
                tot_fund = trades_df["Funding ($)"].sum()

                eq_df["peak"] = eq_df["equity"].cummax()
                eq_df["dd"] = np.where(eq_df["peak"] > 0, (eq_df["equity"] - eq_df["peak"]) / eq_df["peak"] * 100, 0)
                max_dd = eq_df["dd"].min()

                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Final Balance", f"${final_cap:,.2f}", f"{net_pnl:+,.2f}$")
                c2.metric("Total Trades", tot_t)
                c3.metric("Win Rate", f"{win_rate:.1f}%")
                c4.metric("Max Drawdown", f"{max_dd:.2f}%")

                st.subheader("💸 Fees & Slippage Breakdown")
                k1, k2, k3 = st.columns(3)
                k1.metric("Total Fees", f"${tot_fees:,.2f}")
                k2.metric("Total Slippage", f"${tot_slip:,.2f}")
                k3.metric("Total Funding", f"${tot_fund:,.2f}")

                st.subheader("Equity Curve")
                st.line_chart(eq_df.set_index("timestamp")["equity"])

                st.subheader("Trade History")
                st.dataframe(trades_df, use_container_width=True)
            else:
                st.warning("આ સમયગાળામાં આ ચોક્કસ pattern અને crossover નિયમો મુજબ કોઈ ટ્રેડ મળ્યો નથી. Days વધારીને તપાસો.")