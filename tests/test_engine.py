import numpy as np
import pandas as pd
import pytest
from engine import normalize_ohlcv, indicators, backtest_swing

def sample_prices(n=260):
    idx=pd.bdate_range("2024-01-01",periods=n)
    close=np.linspace(1000,1800,n)+np.sin(np.arange(n)/5)*12
    op=close*(1+np.sin(np.arange(n))/500)
    return pd.DataFrame({"Open":op,"High":np.maximum(op,close)*1.01,
      "Low":np.minimum(op,close)*.99,"Close":close,"Volume":np.full(n,1_000_000)},index=idx)

def test_indicators():
    x=indicators(sample_prices())
    assert {"SMA20","RSI","MACD","ATRpct"}.issubset(x.columns)
    assert x.iloc[-1].SMA20>0

def test_rejects_missing_columns():
    with pytest.raises(ValueError):
        normalize_ohlcv(pd.DataFrame({"Close":[100]}))

def test_backtest_accounting():
    m,curve,trades=backtest_swing(sample_prices())
    assert m["最終資産"]==pytest.approx(curve.iloc[-1].資産)
    assert m["損益"]==pytest.approx(m["最終資産"]-500_000)
    assert set(["決済日","数量","買値","売値","損益(円)"]).issubset(trades.columns)

def test_cost_parameters_validated():
    with pytest.raises(ValueError):
        backtest_swing(sample_prices(),fee_bps=-1)

def test_curve_dates_from_input():
    df=sample_prices()
    _,curve,trades=backtest_swing(df)
    assert set(curve.index).issubset(set(df.index))
    if len(trades):
        assert set(pd.to_datetime(trades["決済日"])).issubset(set(df.index))
