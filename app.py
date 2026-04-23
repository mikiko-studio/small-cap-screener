"""
小型株スクリーナー（デイトレ・板読み用）
対象：東証グロース・スタンダード市場中心
"""

import streamlit as st
import pandas as pd
import yfinance as yf
from datetime import datetime, timedelta
import concurrent.futures

st.set_page_config(
    page_title="小型株スクリーナー",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

OKUYEN = 1_0000_0000  # 1億円


# ── データ読み込み ────────────────────────────────────────────────────────────

@st.cache_data
def load_builtin_stock_list() -> pd.DataFrame:
    return pd.read_csv("stocks_list.csv", dtype={"code": str})


@st.cache_data(ttl=300)
def download_price_data(codes: tuple) -> pd.DataFrame | None:
    """全銘柄の直近30日 OHLCV を一括取得（5分キャッシュ）"""
    tickers = [f"{c}.T" for c in codes]
    end = datetime.now()
    start = end - timedelta(days=30)
    try:
        data = yf.download(
            tickers,
            start=start.strftime("%Y-%m-%d"),
            end=end.strftime("%Y-%m-%d"),
            progress=False,
            auto_adjust=True,
        )
        return data if not data.empty else None
    except Exception as e:
        st.error(f"株価データ取得エラー: {e}")
        return None


def _get_series(raw: pd.DataFrame, field: str, ticker: str) -> pd.Series | None:
    """MultiIndex / 単一銘柄の両構造に対応してSeriesを返す"""
    try:
        if isinstance(raw.columns, pd.MultiIndex):
            if ticker not in raw[field].columns:
                return None
            return raw[field][ticker].dropna()
        else:
            return raw[field].dropna()
    except Exception:
        return None


def calc_stock_metrics(code: str, raw: pd.DataFrame) -> dict | None:
    """1銘柄分のスクリーニング指標を計算する"""
    ticker = f"{code}.T"
    closes = _get_series(raw, "Close", ticker)
    volumes = _get_series(raw, "Volume", ticker)
    if closes is None or volumes is None:
        return None

    idx = closes.index.intersection(volumes.index)
    closes = closes[idx]
    volumes = volumes[idx]

    # 当日 + 5営業日平均に最低7本必要
    if len(closes) < 7:
        return None

    price_now = float(closes.iloc[-1])
    price_prev = float(closes.iloc[-2])
    vol_today = float(volumes.iloc[-1])
    vol_5avg = float(volumes.iloc[-6:-1].mean())

    if price_prev <= 0 or vol_5avg <= 0:
        return None

    return {
        "code": code,
        "price": price_now,
        "price_change_pct": (price_now - price_prev) / price_prev * 100,
        "volume": vol_today,
        "vol_surge": vol_today / vol_5avg,
        "trading_value_oku": price_now * vol_today / OKUYEN,
    }


def fetch_market_cap_oku(code: str) -> float | None:
    """fast_info から時価総額（億円）を取得する"""
    try:
        mc = yf.Ticker(f"{code}.T").fast_info.market_cap
        return mc / OKUYEN if mc else None
    except Exception:
        return None


def run_screener(
    stock_list: pd.DataFrame,
    raw: pd.DataFrame,
    params: dict,
) -> pd.DataFrame:
    """2フェーズスクリーニング：価格/出来高 → 時価総額"""

    # フェーズ1：価格・出来高フィルタ（ローカル計算のみ）
    phase1: list[dict] = []
    for _, row in stock_list.iterrows():
        m = calc_stock_metrics(row["code"], raw)
        if m is None:
            continue
        if m["price_change_pct"] < params["price_change_min"]:
            continue
        if m["vol_surge"] < params["vol_surge_min"]:
            continue
        if m["trading_value_oku"] < params["tv_min"]:
            continue
        m["name"] = row.get("name", row["code"])
        m["market"] = row.get("market", "")
        phase1.append(m)

    if not phase1:
        return pd.DataFrame()

    # フェーズ2：時価総額を並列取得してフィルタ
    def _attach_mcap(item: dict) -> dict:
        item["market_cap_oku"] = fetch_market_cap_oku(item["code"])
        return item

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        phase2 = list(ex.map(_attach_mcap, phase1))

    results = [
        r for r in phase2
        if r["market_cap_oku"] is not None
        and params["mcap_min"] <= r["market_cap_oku"] <= params["mcap_max"]
    ]
    return pd.DataFrame(results) if results else pd.DataFrame()


# ── UI ───────────────────────────────────────────────────────────────────────

st.title("📊 小型株スクリーナー（デイトレ・板読み用）")
st.caption("東証グロース・スタンダード市場を中心に、出来高急増＋値上がり銘柄をリアルタイムでスクリーニングします")

# サイドバー：スクリーニング条件
with st.sidebar:
    st.header("⚙️ スクリーニング条件")

    st.subheader("📌 時価総額（億円）")
    col1, col2 = st.columns(2)
    with col1:
        mcap_min = st.number_input("下限", value=30, min_value=1, max_value=500, step=5)
    with col2:
        mcap_max = st.number_input("上限", value=200, min_value=10, max_value=2000, step=10)

    st.subheader("📈 出来高急増率")
    vol_surge = st.slider(
        "5日平均比（倍以上）",
        min_value=1.0, max_value=10.0, value=2.0, step=0.5,
        help="当日出来高 ÷ 直近5営業日平均出来高",
    )

    st.subheader("💴 売買代金（億円）")
    tv_min = st.number_input("下限", value=3.0, min_value=0.1, max_value=100.0, step=0.5)

    st.subheader("📉 騰落率（%）")
    pc_min = st.slider("下限", min_value=0.0, max_value=20.0, value=3.0, step=0.5)

    st.divider()

    sort_options = {
        "trading_value_oku": "売買代金",
        "price_change_pct": "騰落率",
        "vol_surge": "出来高急増率",
        "market_cap_oku": "時価総額",
    }
    sort_key = st.selectbox(
        "並び替え",
        list(sort_options.keys()),
        format_func=lambda x: sort_options[x],
    )

    st.divider()
    st.subheader("📂 銘柄リスト")
    uploaded = st.file_uploader(
        "カスタムCSVをアップロード（任意）",
        type=["csv"],
        help=(
            "JPX公式サイト（上場銘柄一覧）からダウンロードしたCSVを使用できます。\n"
            "必須列: code（証券コード）, name（銘柄名）"
        ),
    )

    run_btn = st.button("🔍 スクリーニング実行", use_container_width=True, type="primary")

# 銘柄リスト読み込み
if uploaded is not None:
    try:
        stock_list = pd.read_csv(uploaded, dtype={"code": str})
        required_cols = {"code", "name"}
        if not required_cols.issubset(stock_list.columns):
            st.sidebar.error("CSVに 'code' と 'name' 列が必要です")
            stock_list = load_builtin_stock_list()
        else:
            st.sidebar.success(f"{len(stock_list):,} 銘柄を読み込みました")
    except Exception as e:
        st.sidebar.error(f"CSV読み込みエラー: {e}")
        stock_list = load_builtin_stock_list()
else:
    stock_list = load_builtin_stock_list()

# 現在の対象銘柄数を表示
col_info1, col_info2 = st.columns([2, 1])
with col_info1:
    st.info(
        f"スクリーニング対象: **{len(stock_list):,} 銘柄**　｜　"
        f"価格データは **5分間キャッシュ**されます　｜　"
        f"東証営業時間: 9:00〜11:30 / 12:30〜15:30（JST）"
    )
with col_info2:
    st.info("💡 フル銘柄リストはJPX公式サイトから取得可能です")

params = {
    "mcap_min": mcap_min,
    "mcap_max": mcap_max,
    "vol_surge_min": vol_surge,
    "tv_min": tv_min,
    "price_change_min": pc_min,
}

# スクリーニング実行
if run_btn:
    download_price_data.clear()
    codes = tuple(stock_list["code"].tolist())

    progress_bar = st.progress(0, text="株価データを取得中...（約10〜30秒）")
    raw = download_price_data(codes)
    progress_bar.progress(60, text="スクリーニング中...")

    if raw is not None:
        results = run_screener(stock_list, raw, params)
        progress_bar.progress(100, text="完了")
        progress_bar.empty()

        st.session_state["results"] = results
        st.session_state["updated_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    else:
        progress_bar.empty()

# 結果表示
if "results" in st.session_state:
    results: pd.DataFrame = st.session_state["results"]
    updated_at = st.session_state.get("updated_at", "")

    st.caption(f"最終更新: {updated_at}")

    if results.empty:
        st.warning(
            "条件に合致する銘柄が見つかりませんでした。\n"
            "閾値を下げるか、東証の取引時間内に実行してください。"
        )
    else:
        st.success(f"**{len(results)} 銘柄** が条件に合致しました")

        sorted_df = results.sort_values(sort_key, ascending=False).reset_index(drop=True)

        # 表示用DataFrame
        display_df = pd.DataFrame({
            "証券コード": sorted_df["code"],
            "銘柄名": sorted_df["name"],
            "市場": sorted_df.get("market", ""),
            "現在値（円）": sorted_df["price"].map(lambda x: f"{x:,.0f}"),
            "騰落率（%）": sorted_df["price_change_pct"].map(lambda x: f"{x:+.2f}%"),
            "売買代金（億円）": sorted_df["trading_value_oku"].map(lambda x: f"{x:.1f}"),
            "時価総額（億円）": sorted_df["market_cap_oku"].map(lambda x: f"{x:.0f}"),
            "出来高急増率": sorted_df["vol_surge"].map(lambda x: f"{x:.1f}倍"),
        })

        st.dataframe(display_df, use_container_width=True, hide_index=True)

        # CSVダウンロード
        csv_bytes = sorted_df.to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            label="📥 結果をCSVでダウンロード",
            data=csv_bytes,
            file_name=f"screening_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
            mime="text/csv",
        )

        # 詳細メトリクス（展開パネル）
        with st.expander("📋 詳細数値（生データ）"):
            st.dataframe(
                sorted_df[["code", "name", "price", "price_change_pct",
                            "volume", "vol_surge", "trading_value_oku", "market_cap_oku"]].rename(
                    columns={
                        "code": "証券コード",
                        "name": "銘柄名",
                        "price": "現在値",
                        "price_change_pct": "騰落率(%)",
                        "volume": "出来高",
                        "vol_surge": "出来高急増率(倍)",
                        "trading_value_oku": "売買代金(億)",
                        "market_cap_oku": "時価総額(億)",
                    }
                ),
                use_container_width=True,
                hide_index=True,
            )
else:
    st.info("👈 左のサイドバーで条件を設定し、「スクリーニング実行」ボタンを押してください")
