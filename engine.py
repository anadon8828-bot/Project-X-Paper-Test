import numpy as np
import pandas as pd

INITIAL_CASH = 500_000.0
LOT_SIZE = 100


def normalize_ohlcv(df):
    x = df.copy()
    if isinstance(x.columns, pd.MultiIndex):
        x.columns = x.columns.get_level_values(0)
    x.columns = [str(c).title() for c in x.columns]
    required = ["Open", "High", "Low", "Close", "Volume"]
    missing = [c for c in required if c not in x.columns]
    if missing:
        raise ValueError(f"OHLCV columns missing: {', '.join(missing)}")
    x = x[required].apply(pd.to_numeric, errors="coerce").dropna()
    x = x[~x.index.duplicated(keep="last")].sort_index()
    if (x[["Open", "High", "Low", "Close"]] <= 0).any().any():
        raise ValueError("Prices must be positive")
    if (x["Volume"] < 0).any():
        raise ValueError("Volume cannot be negative")
    return x


def indicators(df):
    x = normalize_ohlcv(df)
    c = x.Close
    x["SMA20"] = c.rolling(20, min_periods=20).mean()
    x["SMA60"] = c.rolling(60, min_periods=60).mean()
    x["SMA100"] = c.rolling(100, min_periods=100).mean()
    delta = c.diff()
    gain = delta.clip(lower=0).ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    rs = gain / loss.replace(0, np.nan)
    x["RSI"] = (100 - 100/(1+rs)).where(loss.ne(0), 100.0)
    ema12 = c.ewm(span=12, adjust=False, min_periods=26).mean()
    ema26 = c.ewm(span=26, adjust=False, min_periods=26).mean()
    x["MACD"] = ema12 - ema26
    x["MACDsig"] = x.MACD.ewm(span=9, adjust=False, min_periods=9).mean()
    x["Turnover20"] = (c*x.Volume).rolling(20, min_periods=20).mean()
    tr = pd.concat([x.High-x.Low, (x.High-c.shift()).abs(), (x.Low-c.shift()).abs()], axis=1).max(axis=1)
    x["ATR"] = tr.rolling(14, min_periods=14).mean()
    x["ATRpct"] = x.ATR/c*100
    return x


def screen_one(code, df):
    x = indicators(df).dropna()
    if x.empty:
        return None
    r = x.iloc[-1]
    checks = {
        "20日平均売買代金5億円以上": r.Turnover20 >= 500_000_000,
        "株価500円以上": r.Close >= 500,
        "SMA20>SMA60>SMA100": r.SMA20 > r.SMA60 > r.SMA100 and r.Close > r.SMA20,
        "MACD強気": r.MACD > r.MACDsig,
        "RSI45〜70": 45 <= r.RSI <= 70,
        "ATR率0.5〜6%": 0.5 <= r.ATRpct <= 6,
    }
    return {
        "コード": str(code), "日付": str(x.index[-1].date()),
        "終値": round(float(r.Close), 1),
        "平均売買代金(億円)": round(float(r.Turnover20)/1e8, 2),
        "RSI": round(float(r.RSI), 1), "ATR率(%)": round(float(r.ATRpct), 2),
        "通過数": int(sum(checks.values())), "全条件通過": bool(all(checks.values())),
        "不通過条件": " / ".join(k for k, v in checks.items() if not v),
    }


def backtest_swing(df, fee_bps=5.0, slippage_bps=10.0,
                   initial_cash=INITIAL_CASH, lot_size=LOT_SIZE):
    """Close-confirmed signals, next-session-open fills; long-only, one position."""
    if fee_bps < 0 or slippage_bps < 0:
        raise ValueError("Costs cannot be negative")
    if initial_cash <= 0 or lot_size <= 0:
        raise ValueError("Initial cash and lot size must be positive")
    x = indicators(df)
    if len(x) < 2:
        raise ValueError("At least two daily bars are required")

    x["entry_signal"] = (
        (x.Close > x.SMA20) & (x.SMA20 > x.SMA60) &
        x.RSI.between(50, 68) & (x.MACD > x.MACDsig)
    ).fillna(False)
    x["exit_signal"] = (
        (x.Close < x.SMA20) | (x.RSI < 45) | (x.MACD < x.MACDsig)
    ).fillna(False)

    cost = (fee_bps + slippage_bps) / 10_000
    cash, qty, entry = float(initial_cash), 0, None
    trades, curve = [], [(x.index[0], float(initial_cash))]

    for i in range(len(x)-1):
        row, nxt = x.iloc[i], x.iloc[i+1]
        if qty == 0 and bool(row.entry_signal):
            fill = float(nxt.Open) * (1 + cost)
            new_qty = int(cash // (fill * lot_size)) * lot_size
            if new_qty:
                qty, entry = new_qty, fill
                cash -= qty * fill
        elif qty and bool(row.exit_signal):
            fill = float(nxt.Open) * (1 - cost)
            proceeds = qty * fill
            pnl = proceeds - qty * entry
            cash += proceeds
            trades.append({
                "決済日": nxt.name, "数量": qty, "買値": entry, "売値": fill,
                "損益(円)": pnl, "損益率(%)": (fill/entry-1)*100,
            })
            qty, entry = 0, None
        curve.append((nxt.name, cash + qty * float(nxt.Close)))

    if qty:
        last = x.iloc[-1]
        fill = float(last.Close) * (1 - cost)
        proceeds = qty * fill
        trades.append({
            "決済日": last.name, "数量": qty, "買値": entry, "売値": fill,
            "損益(円)": proceeds - qty * entry,
            "損益率(%)": (fill/entry-1)*100,
        })
        cash += proceeds
        curve[-1] = (last.name, cash)

    curve_df = pd.DataFrame(curve, columns=["日付", "資産"]).set_index("日付")
    trades_df = pd.DataFrame(
        trades, columns=["決済日", "数量", "買値", "売値", "損益(円)", "損益率(%)"]
    )
    pnl = trades_df["損益(円)"] if len(trades_df) else pd.Series(dtype=float)
    gross_profit = float(pnl[pnl > 0].sum())
    gross_loss = float(-pnl[pnl < 0].sum())
    peak = curve_df["資産"].cummax()
    drawdown = curve_df["資産"] / peak - 1

    # Simple buy-and-hold benchmark: buy at first session open, liquidate at last close.
    first_open, last_close = float(x.Open.iloc[0]), float(x.Close.iloc[-1])
    buy_fill = first_open * (1 + cost)
    benchmark_qty = int(initial_cash // (buy_fill * lot_size)) * lot_size
    benchmark_cash = initial_cash - benchmark_qty * buy_fill
    benchmark_final = benchmark_cash + benchmark_qty * last_close * (1 - cost)

    days = max((x.index[-1] - x.index[0]).days, 1)
    total_return = (cash / initial_cash - 1) * 100
    cagr = ((cash / initial_cash) ** (365.25 / days) - 1) * 100 if cash > 0 else -100.0
    metrics = {
        "初期資金": float(initial_cash), "最終資産": float(cash),
        "損益": float(cash-initial_cash), "総リターン(%)": float(total_return),
        "年率換算リターン(%)": float(cagr),
        "買い持ち最終資産": float(benchmark_final),
        "買い持ちリターン(%)": float((benchmark_final/initial_cash-1)*100),
        "取引回数": int(len(trades_df)),
        "勝率(%)": float((pnl > 0).mean()*100) if len(pnl) else 0.0,
        "平均利益(円)": float(pnl[pnl > 0].mean()) if (pnl > 0).any() else 0.0,
        "平均損失(円)": float(pnl[pnl < 0].mean()) if (pnl < 0).any() else 0.0,
        "期待値(円/取引)": float(pnl.mean()) if len(pnl) else 0.0,
        "PF": gross_profit/gross_loss if gross_loss else (float("inf") if gross_profit else 0.0),
        "最大DD(%)": float(drawdown.min()*100),
    }
    return metrics, curve_df, trades_df
