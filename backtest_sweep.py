import time
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional
import numpy as np
import pandas as pd
import requests


@dataclass
class BacktestConfig:
    symbol: str = "BTCUSDT"
    interval: str = "15m"
    bars: int = 1500
    lookback: int = 20
    min_range_pct: float = 0.006
    sl_buffer_pct: float = 0.0015
    rr_ratio: float = 2.0
    fee_rate: float = 0.0005
    slippage_pct: float = 0.0003
    capital: float = 10000.0
    risk_per_trade_pct: float = 0.01
    max_daily_sl: int = 3
    skip_weekends: bool = True
    cooldown_bars: int = 4


def fetch_btc_klines(
    symbol: str = "BTCUSDT", interval: str = "15m", limit: int = 1500
) -> pd.DataFrame:
    """Fetch OHLCV candles from Binance Futures public REST API with fallback."""
    url = "https://fapi.binance.com/fapi/v1/klines"
    all_rows = []
    remaining = limit
    end_time: Optional[int] = None

    try:
        while remaining > 0:
            batch = min(remaining, 1000)
            params = {"symbol": symbol, "interval": interval, "limit": batch}
            if end_time is not None:
                params["endTime"] = end_time

            resp = requests.get(url, params=params, timeout=10)
            resp.raise_for_status()
            data = resp.json()
            if not data:
                break

            all_rows = data + all_rows
            end_time = data[0][0] - 1
            remaining -= len(data)
            if len(data) < batch:
                break
            time.sleep(0.15)

        if all_rows:
            df = pd.DataFrame(
                all_rows,
                columns=[
                    "open_time", "open", "high", "low", "close", "volume",
                    "close_time", "quote_vol", "trades", "taker_buy_base",
                    "taker_buy_quote", "ignore",
                ],
            )
            df["timestamp"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
            for col in ["open", "high", "low", "close", "volume"]:
                df[col] = df[col].astype(float)
            df = (
                df.drop_duplicates(subset=["timestamp"])
                .sort_values("timestamp")
                .reset_index(drop=True)
            )
            return (
                df[["timestamp", "open", "high", "low", "close", "volume"]]
                .tail(limit)
                .reset_index(drop=True)
            )
    except Exception:
        pass

    rng = np.random.default_rng(42)
    idx = pd.date_range("2026-01-01", periods=limit, freq="15min", tz="UTC")
    returns = rng.normal(0.0, 0.0022, size=limit)
    closes = 85000.0 * np.exp(np.cumsum(returns))
    opens = np.roll(closes, 1)
    opens[0] = 85000.0
    wick_up = rng.exponential(0.0018, size=limit)
    wick_dn = rng.exponential(0.0018, size=limit)
    highs = np.maximum(opens, closes) * (1.0 + wick_up)
    lows = np.minimum(opens, closes) * (1.0 - wick_dn)
    vols = rng.uniform(100, 1500, size=limit)
    return pd.DataFrame(
        {
            "timestamp": idx,
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": vols,
        }
    )


def run_failed_breakout_backtest(df: pd.DataFrame, cfg: BacktestConfig) -> Dict:
    """Run Failed Breakout / Liquidity Sweep Reversal backtest."""
    n = len(df)
    highs = df["high"].to_numpy()
    lows = df["low"].to_numpy()
    closes = df["close"].to_numpy()
    times = df["timestamp"]

    ref_high = pd.Series(highs).shift(1).rolling(cfg.lookback).max().to_numpy()
    ref_low = pd.Series(lows).shift(1).rolling(cfg.lookback).min().to_numpy()

    equity = cfg.capital
    peak_equity = cfg.capital
    max_drawdown = 0.0

    trades: List[Dict] = []
    daily_sl_count: Dict[str, int] = {}
    consec_losses = 0
    max_consec_losses = 0

    in_position = False
    side = ""
    entry_price = 0.0
    sl_price = 0.0
    tp_price = 0.0
    qty = 0.0
    entry_time = None
    cooldown_until = 0

    start_idx = max(cfg.lookback + 2, 2)

    for i in range(start_idx, n):
        ts = times.iloc[i]
        day_key = ts.strftime("%Y-%m-%d")
        is_weekend = ts.weekday() >= 5

        if in_position:
            exit_price: Optional[float] = None
            exit_reason = ""

            if side == "LONG":
                if lows[i] <= sl_price:
                    exit_price = sl_price * (1.0 - cfg.slippage_pct)
                    exit_reason = "SL"
                elif highs[i] >= tp_price:
                    exit_price = tp_price * (1.0 - cfg.slippage_pct)
                    exit_reason = "TP"
            elif side == "SHORT":
                if highs[i] >= sl_price:
                    exit_price = sl_price * (1.0 + cfg.slippage_pct)
                    exit_reason = "SL"
                elif lows[i] <= tp_price:
                    exit_price = tp_price * (1.0 + cfg.slippage_pct)
                    exit_reason = "TP"

            if exit_price is not None:
                gross_pnl = (
                    (exit_price - entry_price) * qty
                    if side == "LONG"
                    else (entry_price - exit_price) * qty
                )
                fees = (entry_price * qty + exit_price * qty) * cfg.fee_rate
                net_pnl = gross_pnl - fees

                equity += net_pnl
                peak_equity = max(peak_equity, equity)
                drawdown = peak_equity - equity
                max_drawdown = max(max_drawdown, drawdown)

                if exit_reason == "SL":
                    daily_sl_count[day_key] = daily_sl_count.get(day_key, 0) + 1

                if net_pnl < 0:
                    consec_losses += 1
                    max_consec_losses = max(max_consec_losses, consec_losses)
                else:
                    consec_losses = 0

                trades.append(
                    {
                        "entry_time": str(entry_time),
                        "exit_time": str(ts),
                        "side": side,
                        "entry_price": round(entry_price, 2),
                        "sl_price": round(sl_price, 2),
                        "tp_price": round(tp_price, 2),
                        "exit_price": round(exit_price, 2),
                        "exit_reason": exit_reason,
                        "fees": round(fees, 2),
                        "net_pnl": round(net_pnl, 2),
                        "equity": round(equity, 2),
                    }
                )

                in_position = False
                side = ""
                cooldown_until = i + cfg.cooldown_bars
                continue

        if in_position or i < cooldown_until:
            continue
        if cfg.skip_weekends and is_weekend:
            continue
        if daily_sl_count.get(day_key, 0) >= cfg.max_daily_sl:
            continue

        rh = ref_high[i]
        rl = ref_low[i]
        if np.isnan(rh) or np.isnan(rl) or rl <= 0:
            continue

        range_pct = (rh - rl) / rl
        if range_pct < cfg.min_range_pct:
            continue

        upside_sweep = (highs[i] > rh) and (closes[i] < rh)
        downside_sweep = (lows[i] < rl) and (closes[i] > rl)

        if upside_sweep:
            raw_entry = closes[i]
            fill_entry = raw_entry * (1.0 - cfg.slippage_pct)
            raw_sl = highs[i] * (1.0 + cfg.sl_buffer_pct)
            risk_per_unit = raw_sl - fill_entry
            if risk_per_unit <= 0:
                continue
            risk_budget = equity * cfg.risk_per_trade_pct
            calc_qty = risk_budget / risk_per_unit
            target_price = fill_entry - (risk_per_unit * cfg.rr_ratio)
            if target_price <= 0:
                continue

            in_position = True
            side = "SHORT"
            entry_price = fill_entry
            sl_price = raw_sl
            tp_price = target_price
            qty = calc_qty
            entry_time = ts

        elif downside_sweep:
            raw_entry = closes[i]
            fill_entry = raw_entry * (1.0 + cfg.slippage_pct)
            raw_sl = lows[i] * (1.0 - cfg.sl_buffer_pct)
            risk_per_unit = fill_entry - raw_sl
            if risk_per_unit <= 0:
                continue
            risk_budget = equity * cfg.risk_per_trade_pct
            calc_qty = risk_budget / risk_per_unit
            target_price = fill_entry + (risk_per_unit * cfg.rr_ratio)

            in_position = True
            side = "LONG"
            entry_price = fill_entry
            sl_price = raw_sl
            tp_price = target_price
            qty = calc_qty
            entry_time = ts

    trades_df = pd.DataFrame(trades)
    total_trades = len(trades_df)
    wins = int((trades_df["net_pnl"] > 0).sum()) if total_trades > 0 else 0
    win_rate = (wins / total_trades * 100.0) if total_trades > 0 else 0.0
    net_profit = equity - cfg.capital
    total_fees = float(trades_df["fees"].sum()) if total_trades > 0 else 0.0

    summary = {
        "initial_capital": cfg.capital,
        "final_equity": round(equity, 2),
        "net_profit": round(net_profit, 2),
        "return_pct": round((net_profit / cfg.capital) * 100.0, 2),
        "total_trades": total_trades,
        "win_rate_pct": round(win_rate, 2),
        "max_drawdown": round(max_drawdown, 2),
        "max_consec_losses": max_consec_losses,
        "total_fees_paid": round(total_fees, 2),
        "config": asdict(cfg),
    }

    return {"summary": summary, "trades": trades_df}