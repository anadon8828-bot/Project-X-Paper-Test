import streamlit as st
import pandas as pd
import yfinance as yf
import plotly.express as px
from engine import normalize_ohlcv, screen_one, backtest_swing

st.set_page_config(page_title="Project X | Paper Test", page_icon="📈", layout="wide")
st.title("Project X｜日本株ペーパー検証室")
st.caption("検証専用。証券口座への接続・実注文・自動発注はありません。")
st.warning("Yahoo Financeの株価データは参考用です。リアルタイム配信や実際の約定価格を保証しません。")

@st.cache_data(ttl=900, show_spinner=False)
def load_prices(codes, period):
    data, errors = {}, {}
    for code in codes:
        try:
            raw = yf.download(f"{code}.T", period=period, interval="1d", auto_adjust=True, progress=False, threads=False)
            if raw is None or raw.empty:
                errors[code] = "データなし"; continue
            df = normalize_ohlcv(raw)
            if len(df) < 110:
                errors[code] = f"データ不足（{len(df)}営業日）"; continue
            age = (pd.Timestamp.now(tz="Asia/Tokyo").date() - pd.Timestamp(df.index[-1]).date()).days
            if age > 7:
                errors[code] = f"最終データが古い（{age}日前）"; continue
            data[code] = df
        except Exception as e:
            errors[code] = str(e)[:160]
    return data, errors

with st.sidebar:
    st.header("検証条件")
    period = st.selectbox("過去データ期間", ["1y", "2y", "5y"], index=2)
    fee = st.number_input("片道手数料（bp）", 0.0, 100.0, 5.0, 1.0)
    slip = st.number_input("片道スリッページ（bp）", 0.0, 100.0, 10.0, 1.0)

watch = pd.read_csv("watchlist.csv", dtype={"symbol": str})
default_codes = ",".join(watch.symbol.astype(str).tolist())
raw = st.text_input("監視銘柄コード（カンマ区切り）", default_codes)
codes = list(dict.fromkeys(v.strip().replace(".T", "") for v in raw.split(",") if v.strip().isdigit()))
if st.button("株価取得・検証", type="primary", disabled=not codes):
    st.session_state["codes"] = codes
    st.session_state["period"] = period

if "codes" not in st.session_state:
    st.info("銘柄コードを確認し、『株価取得・検証』を押してください。")
else:
    with st.spinner("株価データを取得しています…"):
        data, errors = load_prices(st.session_state.codes, st.session_state.period)
    if errors:
        st.warning("取得できなかった銘柄：" + " / ".join(f"{k}: {v}" for k,v in errors.items()))
    if not data:
        st.error("検証可能なデータを取得できませんでした。")
    else:
        rows = [screen_one(code, df) for code,df in data.items()]
        screen_df = pd.DataFrame([r for r in rows if r is not None])
        st.subheader("銘柄スクリーニング")
        st.dataframe(screen_df, use_container_width=True, hide_index=True)
        st.download_button("候補一覧CSV", screen_df.to_csv(index=False).encode("utf-8-sig"), "project_x_screen.csv", "text/csv")
        st.caption("データ最終日：" + str(max(df.index[-1] for df in data.values()).date()) + "｜日足データ。場中のリアルタイム判定ではありません。")
        st.subheader("スイング戦略バックテスト")
        chosen = st.selectbox("検証銘柄", list(data.keys()))
        metrics, curve, trades = backtest_swing(data[chosen], fee, slip)
        cols = st.columns(4)
        cols[0].metric("最終資産", f"¥{metrics['最終資産']:,.0f}")
        cols[1].metric("損益", f"¥{metrics['損益']:,.0f}")
        cols[2].metric("取引回数", str(metrics["取引回数"]))
        cols[3].metric("最大DD", f"{metrics['最大DD(%)']:.2f}%")
        if "買い持ち最終資産" in metrics and "買い持ちリターン(%)" in metrics:
            st.metric("買い持ち比較", "¥{:,.0f}".format(metrics["買い持ち最終資産"]), "{:.2f}%".format(metrics["買い持ちリターン(%)"]))
        else:
            st.info("比較指標を読み込み中です。画面を再読み込みするか、アプリを再起動してください。")
        st.caption("戦略は終値でシグナル確定、翌営業日始値で仮想約定。期間末の保有株は最終終値で手仕舞い。買い持ちは初日の始値で購入し、最終終値で売却する比較値です。")
        st.json({k: ("∞" if v == float("inf") else v) for k, v in metrics.items()})
        if not curve.empty:
            st.plotly_chart(px.line(curve, y="資産", title=f"{chosen} 仮想資産推移"), use_container_width=True)
        st.dataframe(trades, use_container_width=True, hide_index=True)
        if not trades.empty:
            st.download_button("取引履歴CSV", trades.to_csv(index=False).encode("utf-8-sig"), f"project_x_trades_{chosen}.csv", "text/csv")
