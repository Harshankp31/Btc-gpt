import streamlit as st
import pandas as pd
import numpy as np
import requests
from datetime import datetime, timedelta
import time

st.set_page_config(page_title="5-Year Crypto EMA Pullback Backtester", layout="wide")
st.title("⏳ 5-Year Real Data EMA Pullback Backtester")

# --- SIDEBAR SETTINGS ---
st.sidebar.header("⚙️ 5-Year Backtest Settings")
coin_choice = st.sidebar.selectbox("Pair", ["BTC", "ETH", "SOL"])
timeframe = st.sidebar.selectbox("Timeframe (5-yr recommended: 1h / 4h)", ["4h", "1h", "30m", "15m"], index=0)
days_back = st.sidebar.slider("Backtest Days (5 Years = 1825)", 90, 1825, 1825, step=15)

initial_capital = st.sidebar.number_input("Initial Capital ($)", value=1000.0)
risk_per_trade = st.sidebar.slider("Risk per Trade (%)", 0.5, 2.0, 1.0, 0.1) / 100
leverage = st.sidebar.slider("Max Leverage (x)", 1, 5, 2)

pullback_ema = st.sidebar.selectbox("Pullback Zone EMA", ["EMA 20", "EMA 50"], index=0)
band_pct = st.sidebar.slider("Pullback Proximity Band (%)", 0.1, 2.5, 0.5, 0.1) / 100
sl_atr_mult = st.sidebar.slider("Stop-Loss Size (x ATR)", 0.6, 2.5, 1.2, 0.1)
rr_ratio = st.sidebar.slider("Risk-to-Reward Ratio (1 : RR)", 1.5, 4.0, 2.0, 0.25)
max_daily_loss_pct = 0.02

use_ema200 = st.sidebar.checkbox("EMA 200 Trend Filter", value=True)
use_ema20_50 = st.sidebar.checkbox("EMA 20 / 50 Trend Alignment", value=True)
use_vol = st.sidebar.checkbox("Volume > 20-SMA Confirmation", value=False)

st.sidebar.header("💸 Execution Costs")
fee_pct = st.sidebar.number_input("Taker Fee (%)", min_value=0.0, max_value=0.5, value=0.05, step=0.01) / 100
slippage_pct = st.sidebar.number_input("Slippage per Side (%)", min_value=0.0, max_value=0.5, value=0.02, step=0.01) / 100
funding_pct = 0.0001  # 0.01% per 8h

# --- SOURCE 1: CRYPTOCOMPARE ---
def try_cryptocompare(coin, interval, days):
    if interval in ["15m", "30m"]:
        endpoint = "https://min-api.cryptocompare.com/data/v2/histominute"
        agg = 15 if interval == "15m" else 30
        sec_per_candle = agg * 60
    else:
        endpoint = "https://min-api.cryptocompare.com/data/v2/histohour"
        agg = 1 if interval == "1h" else 4
        sec_per_candle = agg * 3600

    now_ts = int(datetime.now().timestamp())
    target_start_ts = int((datetime.now() - timedelta(days=days)).timestamp())
    to_ts = now_ts

    all_frames = []
    batches = 0
    max_batches = 45

    while to_ts > target_start_ts and batches < max_batches:
        batches += 1
        remaining_candles = max(1, (to_ts - target_start_ts) // sec_per_candle)
        limit = int(min(2000, remaining_candles + 20))

        params = {
            "fsym": coin,
            "tsym": "USD",
            "limit": limit,
            "aggregate": agg,
            "toTs": to_ts
        }

        r = requests.get(endpoint, params=params, timeout=20)
        js = r.json()

        if js.get("Response") != "Success":
            raise RuntimeError(f"CryptoCompare: {js.get('Message', 'API error')}")

        rows = js.get("Data", {}).get("Data", [])
        if not rows:
            break

        batch_df = pd.DataFrame(rows)
        all_frames.append(batch_df)

        earliest_time = int(batch_df["time"].min())
        if earliest_time >= to_ts:
            break
        to_ts = earliest_time - sec_per_candle
        time.sleep(0.15)

    if not all_frames:
        raise RuntimeError("CryptoCompare returned empty data")

    df = pd.concat(all_frames, ignore_index=True)
    df = df[df["time"] >= target_start_ts].copy()
    df["timestamp"] = pd.to_datetime(df["time"], unit="s")
    df["volume"] = df["volumeto"]
    df = df[["timestamp", "open", "high", "low", "close", "volume"]].copy()

    for c in ["open", "high", "low", "close", "volume"]:
        df[c] = df[c].astype(float)

    df = df[df["close"] > 0].drop_duplicates(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    if len(df) < 205:
        raise RuntimeError(f"CryptoCompare returned only {len(df)} candles")

    return df, f"CryptoCompare ({batches} batches)"

# --- SOURCE 2: BINANCE PUBLIC KLINES ---
def try_binance_klines(coin, interval, days):
    symbol_map = {"BTC": "BTCUSDT", "ETH": "ETHUSDT", "SOL": "SOLUSDT"}
    symbol = symbol_map.get(coin, "BTCUSDT")

    endpoints = [
        "https://api.binance.com/api/v3/klines",
        "https://data-api.binance.vision/api/v3/klines",
        "https://fapi.binance.com/fapi/v1/klines"
    ]

    start_ms = int((datetime.now() - timedelta(days=days)).timestamp() * 1000)
    end_ms = int(datetime.now().timestamp() * 1000)

    for base_url in endpoints:
        all_rows = []
        cur_start = start_ms
        batches = 0
        ok = True

        while cur_start < end_ms and batches < 120:
            batches += 1
            params = {
                "symbol": symbol,
                "interval": interval,
                "startTime": cur_start,
                "endTime": end_ms,
                "limit": 1000
            }
            try:
                r = requests.get(base_url, params=params, timeout=15)
                res = r.json()
            except Exception:
                ok = False
                break

            if not isinstance(res, list) or len(res) == 0:
                ok = False
                break

            all_rows.extend(res)
            last_open_time = int(res[-1][0])
            next_start = last_open_time + 1
            if next_start <= cur_start:
                break
            cur_start = next_start

            if len(res) < 1000:
                break
            time.sleep(0.1)

        if ok and len(all_rows) >= 205:
            df = pd.DataFrame(all_rows, columns=[
                "open_time", "open", "high", "low", "close", "volume",
                "close_time", "quote_vol", "trades", "taker_base", "taker_quote", "ignore"
            ])
            df["timestamp"] = pd.to_datetime(df["open_time"], unit="ms")
            for c in ["open", "high", "low", "close", "volume"]:
                df[c] = df[c].astype(float)
            df = df[["timestamp", "open", "high", "low", "close", "volume"]]
            df = df[df["close"] > 0].drop_duplicates(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
            if len(df) >= 205:
                host = base_url.split("/")[2]
                return df, f"Binance ({host}, {batches} batches)"

    raise RuntimeError("Binance public klines unavailable or blocked")

# --- SOURCE 3: COINGECKO FALLBACK ---
def try_coingecko(coin, days):
    cg_ids = {"BTC": "bitcoin", "ETH": "ethereum", "SOL": "solana"}
    cg_id = cg_ids.get(coin, "bitcoin")
    cg_days = min(days, 365)

    url = f"https://api.coingecko.com/api/v3/coins/{cg_id}/market_chart"
    params = {"vs_currency": "usd", "days": cg_days}
    r = requests.get(url, params=params, timeout=20)
    js = r.json()

    prices = js.get("prices", [])
    vols = js.get("total_volumes", [])
    if not prices:
        raise RuntimeError(f"CoinGecko error: {js}")

    df = pd.DataFrame(prices, columns=["ms", "close"])
    vol_df = pd.DataFrame(vols, columns=["ms", "volume"])
    df = pd.merge(df, vol_df, on="ms", how="left")
    df["timestamp"] = pd.to_datetime(df["ms"], unit="ms")
    df["open"] = df["close"].shift(1).fillna(df["close"])
    df["high"] = df[["open", "close"]].max(axis=1) * 1.002
    df["low"] = df[["open", "close"]].min(axis=1) * 0.998
    df["volume"] = df["volume"].fillna(0.0)
    df = df[["timestamp", "open", "high", "low", "close", "volume"]]
    df = df.drop_duplicates(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)

    if len(df) < 205:
        raise RuntimeError(f"CoinGecko returned only {len(df)} candles")

    return df, f"CoinGecko ({cg_days}d approx OHLC)"

@st.cache_data(ttl=3600, show_spinner=False)
def fetch_historical_data(coin, interval, days):
    errors = []

    for fn in [
        lambda: try_cryptocompare(coin, interval, days),
        lambda: try_binance_klines(coin, interval, days),
        lambda: try_coingecko(coin, days),
    ]:
        try:
            return fn(), None
        except Exception as e:
            errors.append(str(e))

    return (pd.DataFrame(), ""), " | ".join(errors)

# --- INDICATORS ---
def add_indicators(df):
    df["ema20"] = df["close"].ewm(span=20, adjust=False).mean()
    df["ema50"] = df["close"].ewm(span=50, adjust=False).mean()
    df["ema200"] = df["close"].ewm(span=200, adjust=False).mean()

    high_low = df["high"] - df["low"]
    high_close = (df["high"] - df["close"].shift()).abs()
    low_close = (df["low"] - df["close"].shift()).abs()
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    df["atr"] = tr.rolling(window=14).mean()

    df["vol_sma20"] = df["volume"].rolling(window=20).mean()
    return df

def check_pullback_signal(row):
    if pd.isna(row["atr"]) or pd.isna(row["ema20"]) or pd.isna(row["ema50"]) or row["atr"] <= 0:
        return None

    pb_ema = row["ema20"] if pullback_ema == "EMA 20" else row["ema50"]
    vol_ok = True if not use_vol else (not pd.isna(row["vol_sma20"]) and row["volume"] > row["vol_sma20"])

    long_trend = True
    short_trend = True

    if use_ema200:
        long_trend = long_trend and (row["close"] > row["ema200"])
        short_trend = short_trend and (row["close"] < row["ema200"])

    if use_ema20_50:
        long_trend = long_trend and (row["ema20"] > row["ema50"])
        short_trend = short_trend and (row["ema20"] < row["ema50"])

    long_pb = (row["low"] <= pb_ema * (1 + band_pct)) and (row["close"] > pb_ema) and (row["close"] > row["open"])
    short_pb = (row["high"] >= pb_ema * (1 - band_pct)) and (row["close"] < pb_ema) and (row["close"] < row["open"])

    if long_trend and long_pb and vol_ok:
        return "LONG"
    if short_trend and short_pb and vol_ok:
        return "SHORT"
    return None

# --- BACKTEST ENGINE ---
def run_backtest(df):
    capital = initial_capital
    in_position = False
    pos_type = None
    raw_entry_price = 0.0
    entry_price = 0.0
    sl_price = 0.0
    tp_price = 0.0
    liq_price = 0.0
    qty = 0.0
    entry_time = None

    consecutive_losses = 0
    cooldown_candles = 0
    current_day = None
    daily_start_capital = capital
    daily_locked = False

    long_signals = 0
    short_signals = 0
    trades = []
    equity_curve = []

    for i in range(201, len(df)):
        row = df.iloc[i]
        day = row["timestamp"].date()

        if day != current_day:
            current_day = day
            daily_start_capital = capital
            daily_locked = False

        equity_curve.append({"timestamp": row["timestamp"], "equity": capital})

        if cooldown_candles > 0:
            cooldown_candles -= 1
            continue

        if in_position:
            exit_reason = None
            raw_exit_price = 0.0
            exit_price = 0.0

            if pos_type == "LONG":
                if row["low"] <= liq_price:
                    exit_reason, raw_exit_price, exit_price = "LIQUIDATION", liq_price, liq_price
                elif row["low"] <= sl_price:
                    exit_reason, raw_exit_price, exit_price = "SL", sl_price, sl_price * (1 - slippage_pct)
                elif row["high"] >= tp_price:
                    exit_reason, raw_exit_price, exit_price = "TP", tp_price, tp_price * (1 - slippage_pct)
            else:
                if row["high"] >= liq_price:
                    exit_reason, raw_exit_price, exit_price = "LIQUIDATION", liq_price, liq_price
                elif row["high"] >= sl_price:
                    exit_reason, raw_exit_price, exit_price = "SL", sl_price, sl_price * (1 + slippage_pct)
                elif row["low"] <= tp_price:
                    exit_reason, raw_exit_price, exit_price = "TP", tp_price, tp_price * (1 + slippage_pct)

            if exit_reason:
                if pos_type == "LONG":
                    raw_gross_pnl = (raw_exit_price - raw_entry_price) * qty
                    slippage_cost = abs(entry_price - raw_entry_price) * qty + abs(raw_exit_price - exit_price) * qty
                    gross_pnl = (exit_price - entry_price) * qty
                else:
                    raw_gross_pnl = (raw_entry_price - raw_exit_price) * qty
                    slippage_cost = abs(raw_entry_price - entry_price) * qty + abs(exit_price - raw_exit_price) * qty
                    gross_pnl = (entry_price - exit_price) * qty

                trade_val = (entry_price + exit_price) * qty
                fees = trade_val * fee_pct
                hours_held = max(0.0, (row["timestamp"] - entry_time).total_seconds() / 3600)
                funding_cost = (entry_price * qty) * funding_pct * int(hours_held // 8)

                total_costs = fees + slippage_cost + funding_cost
                net_pnl = gross_pnl - fees - funding_cost
                if exit_reason == "LIQUIDATION":
                    net_pnl = -min(capital, (entry_price * qty) / leverage)

                capital = max(0.0, capital + net_pnl)
                in_position = False

                if net_pnl < 0:
                    consecutive_losses += 1
                    if consecutive_losses >= 2:
                        cooldown_candles = 8
                        consecutive_losses = 0
                else:
                    consecutive_losses = 0

                if daily_start_capital > 0 and (daily_start_capital - capital) / daily_start_capital >= max_daily_loss_pct:
                    daily_locked = True

                trades.append({
                    "Entry Time": entry_time,
                    "Exit Time": row["timestamp"],
                    "Year": row["timestamp"].year,
                    "Type": pos_type,
                    "Entry": round(entry_price, 2),
                    "Exit": round(exit_price, 2),
                    "Reason": exit_reason,
                    "Gross PnL ($)": round(raw_gross_pnl, 2),
                    "Fees ($)": round(fees, 2),
                    "Slippage ($)": round(slippage_cost, 2),
                    "Funding ($)": round(funding_cost, 2),
                    "Total Costs ($)": round(total_costs, 2),
                    "Net PnL ($)": round(net_pnl, 2),
                    "Balance ($)": round(capital, 2)
                })
                continue

        if not in_position and not daily_locked and capital > 5:
            sig = check_pullback_signal(row)
            if sig == "LONG":
                long_signals += 1
            elif sig == "SHORT":
                short_signals += 1

            if sig in ["LONG", "SHORT"]:
                sl_dist = sl_atr_mult * row["atr"]
                tp_dist = sl_dist * rr_ratio

                risk_amount = capital * risk_per_trade
                raw_qty = risk_amount / sl_dist
                max_qty = (capital * leverage) / row["close"]
                qty = min(raw_qty, max_qty)

                if qty > 0:
                    pos_type = sig
                    raw_entry_price = row["close"]
                    if sig == "LONG":
                        entry_price = raw_entry_price * (1 + slippage_pct)
                        sl_price = entry_price - sl_dist
                        tp_price = entry_price + tp_dist
                        liq_price = entry_price * (1 - (1 / leverage) + 0.005)
                    else:
                        entry_price = raw_entry_price * (1 - slippage_pct)
                        sl_price = entry_price + sl_dist
                        tp_price = entry_price - tp_dist
                        liq_price = entry_price * (1 + (1 / leverage) - 0.005)

                    in_position = True
                    entry_time = row["timestamp"]

    return pd.DataFrame(trades), pd.DataFrame(equity_curve), capital, long_signals, short_signals

# --- RUN APP ---
if st.button("🚀 Run Backtest"):
    with st.spinner("Fetching market data from available sources & running simulation..."):
        (df, source_info), err = fetch_historical_data(coin_choice, timeframe, days_back)

        if df.empty or len(df) < 205:
            st.error(f"Data fetch error: {err}")
        else:
            start_dt = df["timestamp"].iloc[0].strftime("%Y-%m-%d")
            end_dt = df["timestamp"].iloc[-1].strftime("%Y-%m-%d")
            st.success(f"Source: {source_info} | Range: {start_dt} to {end_dt} | Candles: {len(df)}")

            df = add_indicators(df)
            trades_df, eq_df, final_cap, l_sig, s_sig = run_backtest(df)
            st.info(f"Raw Long Signals: {l_sig} | Raw Short Signals: {s_sig}")

            if not trades_df.empty:
                total_trades = len(trades_df)
                wins = len(trades_df[trades_df["Net PnL ($)"] > 0])
                win_rate = (wins / total_trades) * 100
                net_profit = final_cap - initial_capital

                total_fees_paid = trades_df["Fees ($)"].sum()
                total_slippage_paid = trades_df["Slippage ($)"].sum()
                total_funding_paid = trades_df["Funding ($)"].sum()
                total_all_costs = total_fees_paid + total_slippage_paid + total_funding_paid

                eq_df["peak"] = eq_df["equity"].cummax()
                eq_df["dd"] = np.where(eq_df["peak"] > 0, (eq_df["equity"] - eq_df["peak"]) / eq_df["peak"] * 100, 0)
                max_dd = eq_df["dd"].min()

                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Final Balance", f"${final_cap:,.2f}", f"{net_profit:+,.2f}$")
                c2.metric("Total Trades", total_trades)
                c3.metric("Win Rate", f"{win_rate:.1f}%")
                c4.metric("Max Drawdown", f"{max_dd:.2f}%")

                st.subheader("💸 Fees & Execution Costs Breakdown")
                k1, k2, k3, k4 = st.columns(4)
                k1.metric("Total Trading Fees", f"${total_fees_paid:,.2f}")
                k2.metric("Total Slippage Cost", f"${total_slippage_paid:,.2f}")
                k3.metric("Total Funding Cost", f"${total_funding_paid:,.2f}")
                k4.metric("Total Costs Impact", f"-${total_all_costs:,.2f}")

                st.subheader("📅 Year-by-Year Performance")
                yearly = trades_df.groupby("Year").agg(
                    Trades=("Net PnL ($)", "count"),
                    Wins=("Net PnL ($)", lambda s: (s > 0).sum()),
                    Net_PnL=("Net PnL ($)", "sum"),
                    Fees=("Fees ($)", "sum"),
                    Slippage=("Slippage ($)", "sum")
                ).reset_index()
                yearly["Win Rate (%)"] = (yearly["Wins"] / yearly["Trades"] * 100).round(1)
                yearly["Net_PnL"] = yearly["Net_PnL"].round(2)
                yearly["Fees"] = yearly["Fees"].round(2)
                yearly["Slippage"] = yearly["Slippage"].round(2)
                st.dataframe(yearly, use_container_width=True)

                st.subheader("Equity Curve")
                st.line_chart(eq_df.set_index("timestamp")["equity"])

                st.subheader("Trade History (with Fees & Slippage)")
                st.dataframe(trades_df, use_container_width=True)
            else:
                st.warning("આ સમયગાળા દરમિયાન કોઈ ટ્રેડ મળ્યો નથી.")