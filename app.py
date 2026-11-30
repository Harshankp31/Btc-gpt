import streamlit as st
import pandas as pd
import numpy as np
import requests
from datetime import datetime, timedelta

st.set_page_config(page_title="EMA Pullback Algo Backtester", layout="wide")
st.title("🔄 Crypto EMA Pullback Algo Backtester")

# --- SIDEBAR SETTINGS ---
st.sidebar.header("⚙️ Pullback Strategy & Risk Settings")
coin_choice = st.sidebar.selectbox("Pair", ["BTC", "ETH", "SOL"])
timeframe = st.sidebar.selectbox("Timeframe", ["15m", "30m", "1h", "4h"], index=2)
days_back = st.sidebar.slider("Backtest Days", 30, 365, 180)

initial_capital = st.sidebar.number_input("Initial Capital ($)", value=1000.0)
risk_per_trade = st.sidebar.slider("Risk per Trade (%)", 0.5, 2.0, 1.0, 0.1) / 100
leverage = st.sidebar.slider("Max Leverage (x)", 1, 5, 2)

pullback_ema = st.sidebar.selectbox("Pullback Zone EMA", ["EMA 20", "EMA 50"], index=0)
band_pct = st.sidebar.slider("Pullback Proximity Band (%)", 0.1, 2.0, 0.5, 0.1) / 100
sl_atr_mult = st.sidebar.slider("Stop-Loss Size (x ATR)", 0.6, 2.5, 1.2, 0.1)
rr_ratio = st.sidebar.slider("Risk-to-Reward Ratio (1 : RR)", 1.5, 4.0, 2.0, 0.25)
max_daily_loss_pct = 0.02

# Optional filters
use_ema200 = st.sidebar.checkbox("EMA 200 Trend Filter", value=True)
use_ema20_50 = st.sidebar.checkbox("EMA 20 / 50 Trend Alignment", value=True)
use_vol = st.sidebar.checkbox("Volume > 20-SMA Confirmation", value=False)

# Costs
st.sidebar.header("💸 Execution Costs")
fee_pct = st.sidebar.number_input("Taker Fee (%)", min_value=0.0, max_value=0.5, value=0.05, step=0.01) / 100
slippage_pct = st.sidebar.number_input("Slippage per Side (%)", min_value=0.0, max_value=0.5, value=0.02, step=0.01) / 100
funding_pct = 0.0001  # 0.01% per 8h

# --- FETCH DATA ---
@st.cache_data(ttl=600)
def fetch_market_data(coin, interval, days):
    try:
        if interval in ["15m", "30m"]:
            endpoint = "https://min-api.cryptocompare.com/data/v2/histominute"
            agg = 15 if interval == "15m" else 30
            limit = min(2000, days * 24 * (60 // agg))
        else:
            endpoint = "https://min-api.cryptocompare.com/data/v2/histohour"
            agg = 1 if interval == "1h" else 4
            limit = min(2000, (days * 24) // agg)

        params = {
            "fsym": coin,
            "tsym": "USD",
            "limit": limit,
            "aggregate": agg
        }
        r = requests.get(endpoint, params=params, timeout=15)
        data = r.json()

        if data.get("Response") == "Success" and data.get("Data", {}).get("Data"):
            rows = data["Data"]["Data"]
            df = pd.DataFrame(rows)
            df["timestamp"] = pd.to_datetime(df["time"], unit="s")
            df["volume"] = df["volumeto"]
            df = df[["timestamp", "open", "high", "low", "close", "volume"]].copy()
            for c in ["open", "high", "low", "close", "volume"]:
                df[c] = df[c].astype(float)
            df = df[df["close"] > 0].drop_duplicates(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
            if len(df) >= 205:
                return df, "CryptoCompare"
    except Exception:
        pass

    cg_ids = {"BTC": "bitcoin", "ETH": "ethereum", "SOL": "solana"}
    cg_id = cg_ids.get(coin, "bitcoin")
    try:
        cg_days = min(days, 90)
        url = f"https://api.coingecko.com/api/v3/coins/{cg_id}/market_chart"
        params = {"vs_currency": "usd", "days": cg_days}
        r = requests.get(url, params=params, timeout=15)
        js = r.json()
        prices = js.get("prices", [])
        vols = js.get("total_volumes", [])
        if prices:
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
            if len(df) >= 205:
                return df, "CoinGecko (approx OHLC)"
    except Exception as e:
        return pd.DataFrame(), f"All data sources failed: {e}"

    return pd.DataFrame(), "Insufficient candles returned from APIs."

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

    # Long pullback: price dips near pullback EMA and closes back above it
    long_pb = (row["low"] <= pb_ema * (1 + band_pct)) and (row["close"] > pb_ema) and (row["close"] > row["open"])

    # Short pullback: price rallies near pullback EMA and closes back below it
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
if st.button("🚀 Run Pullback Backtest"):
    with st.spinner("Fetching market data & running pullback backtest..."):
        df, source_or_err = fetch_market_data(coin_choice, timeframe, days_back)

        if df.empty:
            st.error(f"Data fetch problem: {source_or_err}")
        else:
            st.success(f"Data Source: {source_or_err} | Candles: {len(df)} | Zone: {pullback_ema} (±{band_pct*100:.1f}%) | SL: {sl_atr_mult}x ATR | RR: 1:{rr_ratio}")
            df = add_indicators(df)
            trades_df, eq_df, final_cap, l_sig, s_sig = run_backtest(df)

            st.info(f"Raw Long Pullback Signals: {l_sig} | Raw Short Pullback Signals: {s_sig}")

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

                st.subheader("Equity Curve")
                st.line_chart(eq_df.set_index("timestamp")["equity"])

                st.subheader("Trade History (with Fees & Slippage)")
                st.dataframe(trades_df, use_container_width=True)
            else:
                st.warning("આ pullback નિયમો પર કોઈ ટ્રેડ મળ્યો નથી. Pullback Proximity Band (%) વધારીને અથવા EMA 50 પસંદ કરીને ફરી પ્રયાસ કરો.")