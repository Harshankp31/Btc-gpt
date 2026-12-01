import streamlit as st
from backtest_sweep import BacktestConfig, fetch_btc_klines, run_failed_breakout_backtest

st.set_page_config(
    page_title="BTC Liquidity Sweep Backtest",
    page_icon="📉",
    layout="wide",
)

st.title("BTC Failed Breakout / Liquidity Sweep Backtest")
st.caption("Rule-based reversal backtest with trading fees, slippage, daily SL cap, and weekend filter")

with st.sidebar:
    st.header("Backtest Settings")
    symbol = st.text_input("Symbol", value="BTCUSDT").strip().upper() or "BTCUSDT"
    interval = st.selectbox("Timeframe", options=["5m", "15m", "1h"], index=1)
    bars = st.slider("Number of Candles", min_value=300, max_value=3000, value=1500, step=100)

    st.divider()
    st.header("Strategy & Risk")
    lookback = st.slider("Lookback Candles", min_value=6, max_value=60, value=20, step=2)
    min_range_pct = st.slider("Min Range Width (%)", min_value=0.1, max_value=3.0, value=0.6, step=0.1)
    sl_buffer_pct = st.slider("SL Wick Buffer (%)", min_value=0.05, max_value=1.0, value=0.15, step=0.05)
    rr_ratio = st.slider("Risk : Reward Ratio", min_value=1.0, max_value=5.0, value=2.0, step=0.25)
    risk_per_trade_pct = st.slider("Risk per Trade (%)", min_value=0.25, max_value=5.0, value=1.0, step=0.25)
    max_daily_sl = st.slider("Max Daily Stop-Loss", min_value=1, max_value=8, value=3, step=1)
    cooldown_bars = st.slider("Cooldown Candles After Trade", min_value=0, max_value=20, value=4, step=1)
    skip_weekends = st.checkbox("Skip Weekends (Sat/Sun)", value=True)

    st.divider()
    st.header("Execution Costs")
    capital = st.number_input("Initial Capital ($)", min_value=100.0, max_value=1000000.0, value=10000.0, step=500.0)
    fee_pct = st.number_input("Fee per Side (%)", min_value=0.0, max_value=0.5, value=0.05, step=0.01)
    slippage_pct = st.number_input("Slippage per Side (%)", min_value=0.0, max_value=0.5, value=0.03, step=0.01)

    st.button("Refresh Backtest", type="primary", use_container_width=True)

cfg = BacktestConfig(
    symbol=symbol,
    interval=interval,
    bars=bars,
    lookback=lookback,
    min_range_pct=min_range_pct / 100.0,
    sl_buffer_pct=sl_buffer_pct / 100.0,
    rr_ratio=rr_ratio,
    fee_rate=fee_pct / 100.0,
    slippage_pct=slippage_pct / 100.0,
    capital=capital,
    risk_per_trade_pct=risk_per_trade_pct / 100.0,
    max_daily_sl=max_daily_sl,
    skip_weekends=skip_weekends,
    cooldown_bars=cooldown_bars,
)

with st.spinner("Fetching data and running backtest..."):
    df = fetch_btc_klines(cfg.symbol, cfg.interval, cfg.bars)
    result = run_failed_breakout_backtest(df, cfg)

summary = result["summary"]
trades_df = result["trades"]

col1, col2, col3, col4, col5 = st.columns(5)
col1.metric("Net Profit", f"${summary['net_profit']:,.2f}", f"{summary['return_pct']}%")
col2.metric("Final Equity", f"${summary['final_equity']:,.2f}")
col3.metric("Win Rate", f"{summary['win_rate_pct']}%", f"{summary['total_trades']} trades")
col4.metric("Max Drawdown", f"${summary['max_drawdown']:,.2f}")
col5.metric("Max Loss Streak", f"{summary['max_consec_losses']}")

st.caption(f"Total Fees Paid: ${summary['total_fees_paid']:,.2f} | Latest Candle: {df['timestamp'].iloc[-1]}")

if not trades_df.empty:
    tab1, tab2, tab3 = st.tabs(["Equity Curve", "Trade Log", "Recent Candles"])

    with tab1:
        st.line_chart(trades_df.set_index("exit_time")["equity"], use_container_width=True)

    with tab2:
        st.dataframe(trades_df, use_container_width=True, hide_index=True)
        csv_data = trades_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download Trades CSV",
            data=csv_data,
            file_name=f"{cfg.symbol}_{cfg.interval}_sweep_trades.csv",
            mime="text/csv",
        )

    with tab3:
        st.dataframe(df.tail(50), use_container_width=True, hide_index=True)
else:
    st.warning("આ પેરામીટર્સ સાથે કોઈ ટ્રેડ મળ્યો નથી. Lookback અથવા Min Range Width (%) ઘટાડીને ફરી પ્રયાસ કરો.")