import streamlit as st
import pandas as pd
import numpy as np
import requests
from datetime import datetime, timedelta

st.set_page_config(page_title="EMA + RSI + ATR Algo Backtester", layout="wide")
st.title("📈 Crypto Trend-Momentum Algo Backtester")

# --- SIDEBAR SETTINGS ---
st.sidebar.header("⚙️ Strategy & Risk Settings")
symbol = st.sidebar.selectbox("Pair", ["BTCUSDT", "ETHUSDT", "SOLUSDT"])
timeframe = st.sidebar.selectbox("Timeframe", ["15m", "30m", "1h", "4h"], index=0)
days_back = st.sidebar.slider("Backtest Days", 30, 365, 90)

initial_capital = st.sidebar.number_input("Initial Capital ($)", value=1000.0)
risk_per_trade = st.sidebar.slider("Risk per Trade (%)", 0.5, 2.0, 1.0, 0.1) / 100
leverage = st.sidebar.slider("Max Leverage (x)", 1, 5, 2)
max_daily_loss_pct = 0.02  # 2% Daily Loss Limit

# Costs
fee_pct = 0.0005      # 0.05% taker fee
slippage_pct = 0.0002 # 0.02% slippage
funding_pct = 0.0001  # 0.01% every 8 hours

# --- FETCH DATA FROM BINANCE ---
@st.cache_data(ttl=3600)
def fetch_binance_data(symbol, interval, days):
    url = "https://fapi.binance.com/fapi/v1/klines"
    end_time = int(datetime.now().timestamp() * 1000)
    start_time = int((datetime.now() - timedelta(days=days)).timestamp() * 1000)
    
    all_data = []
    while start_time < end_time:
        params = {"symbol": symbol, "interval": interval, "startTime": start_time, "limit": 1500}
        res = requests.get(url, params=params).json()
        if not res or isinstance(res, dict):
            break
        all_data.extend(res)
        start_time = res[-1][0] + 1
        
    df = pd.DataFrame(all_data, columns=[
        "timestamp", "open", "high", "low", "close", "volume",
        "close_time", "qav", "num_trades", "taker_base_vol", "taker_quote_vol", "ignore"
    ])
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = df[col].astype(float)
    return df

# --- INDICATORS CALCULATION ---
def add_indicators(df):
    df["ema20"] = df["close"].ewm(span=20, adjust=False).mean()
    df["ema50"] = df["close"].ewm(span=50, adjust=False).mean()
    df["ema200"] = df["close"].ewm(span=200, adjust=False).mean()
    
    # RSI 14
    delta = df["close"].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    df["rsi"] = 100 - (100 / (1 + rs))
    
    # ATR 14
    high_low = df["high"] - df["low"]
    high_close = np.abs(df["high"] - df["close"].shift())
    low_close = np.abs(df["low"] - df["close"].shift())
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    df["atr"] = tr.rolling(window=14).mean()
    
    # Volume SMA 20
    df["vol_sma20"] = df["volume"].rolling(window=20).mean()
    return df

# --- BACKTEST ENGINE ---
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
    
    trades = []
    equity_curve = []

    for i in range(201, len(df)):
        row = df.iloc[i]
        prev = df.iloc[i - 1]
        day = row["timestamp"].date()
        
        # Reset daily tracking
        if day != current_day:
            current_day = day
            daily_start_capital = capital
            daily_locked = False
            
        equity_curve.append({"timestamp": row["timestamp"], "equity": capital})
        
        if cooldown_candles > 0:
            cooldown_candles -= 1
            continue

        # CHECK EXIT IF IN POSITION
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
                    
            elif pos_type == "SHORT":
                if row["high"] >= liq_price:
                    exit_reason, exit_price = "LIQUIDATION", liq_price
                elif row["high"] >= sl_price:
                    exit_reason, exit_price = "SL", sl_price * (1 + slippage_pct)
                elif row["low"] <= tp_price:
                    exit_reason, exit_price = "TP", tp_price * (1 + slippage_pct)
                    
            if exit_reason:
                # Calculate PnL
                if pos_type == "LONG":
                    gross_pnl = (exit_price - entry_price) * qty
                else:
                    gross_pnl = (entry_price - exit_price) * qty
                    
                # Fees & Funding
                trade_val = (entry_price + exit_price) * qty
                fees = trade_val * fee_pct
                hours_held = (row["timestamp"] - entry_time).total_seconds() / 3600
                funding_cost = (entry_price * qty) * funding_pct * int(hours_held // 8)
                
                net_pnl = gross_pnl - fees - funding_cost
                if exit_reason == "LIQUIDATION":
                    net_pnl = -(entry_price * qty) / leverage  # Margin wiped
                    
                capital += net_pnl
                in_position = False
                
                # Update Loss Streaks & Daily Limit
                if net_pnl < 0:
                    consecutive_losses += 1
                    if consecutive_losses >= 2:
                        cooldown_candles = 8  # Pause for 8 candles after 2 losses
                        consecutive_losses = 0
                else:
                    consecutive_losses = 0
                    
                if (daily_start_capital - capital) / daily_start_capital >= max_daily_loss_pct:
                    daily_locked = True
                    
                trades.append({
                    "Entry Time": entry_time, "Exit Time": row["timestamp"],
                    "Type": pos_type, "Entry": round(entry_price, 2), "Exit": round(exit_price, 2),
                    "Reason": exit_reason, "Net PnL ($)": round(net_pnl, 2), "Balance ($)": round(capital, 2)
                })
                continue

        # CHECK ENTRY CONDITIONS (On Candle Close)
        if not in_position and not daily_locked and capital > 10:
            vol_confirm = row["volume"] > row["vol_sma20"]
            
            # Long Signal
            long_cond = (
                row["close"] > row["ema200"] and
                row["ema20"] > row["ema50"] and
                prev["rsi"] <= 50 and row["rsi"] > 50 and
                vol_confirm
            )
            
            # Short Signal
            short_cond = (
                row["close"] < row["ema200"] and
                row["ema20"] < row["ema50"] and
                prev["rsi"] >= 50 and row["rsi"] < 50 and
                vol_confirm
            )
            
            if long_cond or short_cond:
                atr_val = row["atr"]
                sl_dist = 1.5 * atr_val
                tp_dist = 3.0 * atr_val
                
                # Position Sizing based on 0.5-1% risk & 2x Leverage cap
                risk_amount = capital * risk_per_trade
                raw_qty = risk_amount / sl_dist
                max_qty = (capital * leverage) / row["close"]
                qty = min(raw_qty, max_qty)
                
                if long_cond:
                    pos_type = "LONG"
                    entry_price = row["close"] * (1 + slippage_pct)
                    sl_price = entry_price - sl_dist
                    tp_price = entry_price + tp_dist
                    liq_price = entry_price * (1 - (1 / leverage) + 0.005)
                else:
                    pos_type = "SHORT"
                    entry_price = row["close"] * (1 - slippage_pct)
                    sl_price = entry_price + sl_dist
                    tp_price = entry_price - tp_dist
                    liq_price = entry_price * (1 + (1 / leverage) - 0.005)
                    
                in_position = True
                entry_time = row["timestamp"]

    return pd.DataFrame(trades), pd.DataFrame(equity_curve), capital

# --- RUN APP ---
if st.button("🚀 Run Backtest"):
    with st.spinner("Fetching market data & running simulation..."):
        df = fetch_binance_data(symbol, timeframe, days_back)
        df = add_indicators(df)
        trades_df, eq_df, final_cap = run_backtest(df)
        
        if not trades_df.empty:
            total_trades = len(trades_df)
            wins = len(trades_df[trades_df["Net PnL ($)"] > 0])
            win_rate = (wins / total_trades) * 100
            net_profit = final_cap - initial_capital
            
            # Max Drawdown
            eq_df["peak"] = eq_df["equity"].cummax()
            eq_df["dd"] = (eq_df["equity"] - eq_df["peak"]) / eq_df["peak"] * 100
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
            st.warning("આ સમયગાળા દરમિયાન કોઈ ટ્રેડ મળ્યો નથી. Timeframe અથવા Days બદલીને ફરી પ્રયાસ કરો.")