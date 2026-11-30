import streamlit as st
import pandas as pd
import numpy as np
import requests
from datetime import datetime, timedelta

st.set_page_config(page_title="EMA + RSI + ATR Algo Backtester", layout="wide")
st.title("📈 Crypto Trend-Momentum Algo Backtester (Debug Mode)")

# --- SIDEBAR SETTINGS ---
st.sidebar.header("⚙️ Strategy & Risk Settings")
symbol = st.sidebar.selectbox("Pair", ["BTCUSDT", "ETHUSDT", "SOLUSDT"])
timeframe = st.sidebar.selectbox("Timeframe", ["15m", "30m", "1h", "4h"], index=0)
days_back = st.sidebar.slider("Backtest Days", 30, 365, 180)

initial_capital = st.sidebar.number_input("Initial Capital ($)", value=1000.0)
risk_per_trade = st.sidebar.slider("Risk per Trade (%)", 0.5, 2.0, 1.0, 0.1) / 100
leverage = st.sidebar.slider("Max Leverage (x)", 1, 5, 2)
max_daily_loss_pct = 0.02

# Test toggles (Debug)
use_ema200 = st.sidebar.checkbox("Require EMA 200 Filter", value=True)
use_ema20_50 = st.sidebar.checkbox("Require EMA 20/50 Filter", value=True)
use_rsi = st.sidebar.checkbox("Require RSI >/< 50 Filter", value=True)
use_vol = st.sidebar.checkbox("Require Volume > SMA20 Filter", value=True)

fee_pct = 0.0005
slippage_pct = 0.0002
funding_pct = 0.0001

@st.cache_data(ttl=600)
def fetch_binance_data(symbol, interval, days):
    url = "https://fapi.binance.com/fapi/v1/klines"
    end_time = int(datetime.now().timestamp() * 1000)
    start_time = int((datetime.now() - timedelta(days=days)).timestamp() * 1000)

    all_data = []
    while start_time < end_time:
        params = {"symbol": symbol, "interval": interval, "startTime": start_time, "limit": 1500}
        try:
            r = requests.get(url, params=params, timeout=15)
            res = r.json()
        except Exception as e:
            return pd.DataFrame(), f"Request error: {e}"

        if not isinstance(res, list) or len(res) == 0:
            return pd.DataFrame(), f"API response: {res}"

        all_data.extend(res)
        start_time = res[-1][0] + 1
        if len(res) < 1500:
            break

    df = pd.DataFrame(all_data, columns=[
        "timestamp", "open", "high", "low", "close", "volume",
        "close_time", "qav", "num_trades", "taker_base_vol", "taker_quote_vol", "ignore"
    ])
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = df[col].astype(float)
    df = df.drop_duplicates(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    return df, None

def add_indicators(df):
    df["ema20"] = df["close"].ewm(span=20, adjust=False).mean()
    df["ema50"] = df["close"].ewm(span=50, adjust=False).mean()
    df["ema200"] = df["close"].ewm(span=200, adjust=False).mean()

    delta = df["close"].diff()
    gain = delta.where(delta > 0, 0.0).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0.0)).rolling(window=14).mean()
    rs = gain / loss.replace(0, np.nan)
    df["rsi"] = 100 - (100 / (1 + rs))

    high_low = df["high"] - df["low"]
    high_close = (df["high"] - df["close"].shift()).abs()
    low_close = (df["low"] - df["close"].shift()).abs()
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    df["atr"] = tr.rolling(window=14).mean()

    df["vol_sma20"] = df["volume"].rolling(window=20).mean()
    return df

def check_signal(row):
    if pd.isna(row["atr"]) or pd.isna(row["rsi"]) or pd.isna(row["vol_sma20"]) or row["atr"] <= 0:
        return None

    long_ok = True
    short_ok = True

    if use_ema200:
        long_ok = long_ok and (row["close"] > row["ema200"])
        short_ok = short_ok and (row["close"] < row["ema200"])

    if use_ema20_50:
        long_ok = long_ok and (row["ema20"] > row["ema50"])
        short_ok = short_ok and (row["ema20"] < row["ema50"])

    if use_rsi:
        long_ok = long_ok and (row["rsi"] > 50)
        short_ok = short_ok and (row["rsi"] < 50)

    if use_vol:
        long_ok = long_ok and (row["volume"] > row["vol_sma20"])
        short_ok = short_ok and (row["volume"] > row["vol_sma20"])

    if long_ok:
        return "LONG"
    if short_ok:
        return "SHORT"
    return None

def run_backtest(df):
    capital = initial_capital
    in_position = False
    pos_type = None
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
            exit_price = 0.0

            if pos_type == "LONG":
                if row["low"] <= liq_price:
                    exit_reason, exit_price = "LIQUIDATION", liq_price
                elif row["low"] <= sl_price:
                    exit_reason, exit_price = "SL", sl_price * (1 - slippage_pct)
                elif row["high"] >= tp_price:
                    exit_reason, exit_price = "TP", tp_price * (1 - slippage_pct)
            else:
                if row["high"] >= liq_price:
                    exit_reason, exit_price = "LIQUIDATION", liq_price
                elif row["high"] >= sl_price:
                    exit_reason, exit_price = "SL", sl_price * (1 + slippage_pct)
                elif row["low"] <= tp_price:
                    exit_reason, exit_price = "TP", tp_price * (1 + slippage_pct)

            if exit_reason:
                gross_pnl = (exit_price - entry_price) * qty if pos_type == "LONG" else (entry_price - exit_price) * qty
                trade_val = (entry_price + exit_price) * qty
                fees = trade_val * fee_pct
                hours_held = max(0.0, (row["timestamp"] - entry_time).total_seconds() / 3600)
                funding_cost = (entry_price * qty) * funding_pct * int(hours_held // 8)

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
                    "Net PnL ($)": round(net_pnl, 2),
                    "Balance ($)": round(capital, 2)
                })
                continue

        if not in_position and not daily_locked and capital > 5:
            sig = check_signal(row)
            if sig == "LONG":
                long_signals += 1
            elif sig == "SHORT":
                short_signals += 1

            if sig in ["LONG", "SHORT"]:
                sl_dist = 1.5 * row["atr"]
                tp_dist = 3.0 * row["atr"]

                risk_amount = capital * risk_per_trade
                raw_qty = risk_amount / sl_dist
                max_qty = (capital * leverage) / row["close"]
                qty = min(raw_qty, max_qty)

                if qty > 0:
                    pos_type = sig
                    if sig == "LONG":
                        entry_price = row["close"] * (1 + slippage_pct)
                        sl_price = entry_price - sl_dist
                        tp_price = entry_price + tp_dist
                        liq_price = entry_price * (1 - (1 / leverage) + 0.005)
                    else:
                        entry_price = row["close"] * (1 - slippage_pct)
                        sl_price = entry_price + sl_dist
                        tp_price = entry_price - tp_dist
                        liq_price = entry_price * (1 + (1 / leverage) - 0.005)

                    in_position = True
                    entry_time = row["timestamp"]

    return pd.DataFrame(trades), pd.DataFrame(equity_curve), capital, long_signals, short_signals

if st.button("🚀 Run Backtest"):
    with st.spinner("Fetching market data & running simulation..."):
        df, err = fetch_binance_data(symbol, timeframe, days_back)

        if err:
            st.error(f"Data fetch problem: {err}")
        elif df.empty or len(df) < 205:
            st.warning(f"પૂરતો ડેટા મળ્યો નથી. Candles count: {len(df)}")
        else:
            df = add_indicators(df)
            trades_df, eq_df, final_cap, l_sig, s_sig = run_backtest(df)

            st.info(f"Candles loaded: {len(df)} | Raw Long signals seen: {l_sig} | Raw Short signals seen: {s_sig}")

            if not trades_df.empty:
                total_trades = len(trades_df)
                wins = len(trades_df[trades_df["Net PnL ($)"] > 0])
                win_rate = (wins / total_trades) * 100
                net_profit = final_cap - initial_capital

                eq_df["peak"] = eq_df["equity"].cummax()
                eq_df["dd"] = np.where(eq_df["peak"] > 0, (eq_df["equity"] - eq_df["peak"]) / eq_df["peak"] * 100, 0)
                max_dd = eq_df["dd"].min()

                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Final Balance", f"${final_cap:,.2f}", f"{net_profit:+,.2f}$")
                c2.metric("Total Trades", total_trades)
                c3.metric("Win Rate", f"{win_rate:.1f}%")
                c4.metric("Max Drawdown", f"{max_dd:.2f}%")

                st.subheader("Equity Curve")
                st.line_chart(eq_df.set_index("timestamp")["equity"])

                st.subheader("Trade History")
                st.dataframe(trades_df, use_container_width=True)
            else:
                st.warning("કોઈ ટ્રેડ પૂરો થયો નથી. Sidebar માં filters (EMA 200 / RSI / Volume) tick/untick કરીને ચેક કરો.")