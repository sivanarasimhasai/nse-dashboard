"""
NSE Swing Probability Dashboard  (Nifty 50 / .NS tickers)
=========================================================
Three-layer probability engine:
    News & Macro sentiment ........ 40 %
    Technical + volume ............ 35 %
    Market & sector regime ........ 25 %
Technical and regime layers are ML models (Logistic Regression or LightGBM) wrapped in
CalibratedClassifierCV and validated with walk-forward backtesting.
The news layer cannot be back-tested (no free historical headline archive) and is a live overlay.

Run:  streamlit run app.py
Educational tool only - not investment advice.
"""
from __future__ import annotations

import html
import os
import re
import time
import warnings
import zlib
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from urllib.parse import quote_plus
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
from plotly.subplots import make_subplots

warnings.filterwarnings("ignore")

try:
    import yfinance as yf
except Exception:  # pragma: no cover
    yf = None
try:
    import feedparser
except Exception:  # pragma: no cover
    feedparser = None
try:
    from streamlit_autorefresh import st_autorefresh
except Exception:  # pragma: no cover
    st_autorefresh = None

# --------------------------------------------------------------------------------------
# Page config + responsive CSS (phone + PC)
# --------------------------------------------------------------------------------------
st.set_page_config(
    page_title="NSE Swing Probability Dashboard",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
<style>
.block-container {padding-top: 1.2rem; padding-bottom: 2rem; max-width: 1400px;}
.banner {display:flex; flex-wrap:wrap; gap:.6rem; margin-bottom:.8rem;}
.card {flex:1 1 220px; border:1px solid rgba(128,128,128,.28); border-radius:12px;
       padding:.7rem .9rem; background:rgba(128,128,128,.07);}
.card.wide {flex:3 1 340px;}
.card h4 {margin:0 0 .3rem 0; font-size:.78rem; letter-spacing:.04em; text-transform:uppercase; opacity:.7;}
.card .big {font-size:1.35rem; font-weight:700; line-height:1.25;}
.card .small {font-size:.85rem; opacity:.85; line-height:1.4;}
.badge {display:inline-block; padding:.1rem .55rem; border-radius:999px; font-size:.75rem; font-weight:700; color:#fff;}
.b-up {background:#16a34a;} .b-down {background:#dc2626;} .b-side {background:#d97706;} .b-demo {background:#7c3aed;}
@media (max-width: 640px) {
  .block-container {padding: .7rem .55rem 2rem .55rem;}
  .card .big {font-size:1.15rem;}
  h1 {font-size:1.45rem !important;}
}
</style>
""",
    unsafe_allow_html=True,
)

# --------------------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------------------
IST = ZoneInfo("Asia/Kolkata")
BENCH = "^NSEI"
W_NEWS, W_TECH, W_REG = 0.40, 0.35, 0.25
COST = 0.0010  # 10 bps round-trip cost deducted in backtests

# symbol: (company name, sector).  Edit freely - unknown/failed tickers are skipped gracefully.
NIFTY50 = {
    "ADANIENT.NS": ("Adani Enterprises", "Conglomerate"),
    "ADANIPORTS.NS": ("Adani Ports", "Infrastructure"),
    "APOLLOHOSP.NS": ("Apollo Hospitals", "Healthcare"),
    "ASIANPAINT.NS": ("Asian Paints", "Consumer"),
    "AXISBANK.NS": ("Axis Bank", "Banks"),
    "BAJAJ-AUTO.NS": ("Bajaj Auto", "Auto"),
    "BAJFINANCE.NS": ("Bajaj Finance", "Financials"),
    "BAJAJFINSV.NS": ("Bajaj Finserv", "Financials"),
    "BEL.NS": ("Bharat Electronics", "Capital Goods"),
    "BHARTIARTL.NS": ("Bharti Airtel", "Telecom"),
    "CIPLA.NS": ("Cipla", "Pharma"),
    "COALINDIA.NS": ("Coal India", "Energy"),
    "DRREDDY.NS": ("Dr Reddys Laboratories", "Pharma"),
    "EICHERMOT.NS": ("Eicher Motors", "Auto"),
    "ETERNAL.NS": ("Eternal Zomato", "Consumer"),
    "GRASIM.NS": ("Grasim Industries", "Materials"),
    "HCLTECH.NS": ("HCL Technologies", "IT"),
    "HDFCBANK.NS": ("HDFC Bank", "Banks"),
    "HDFCLIFE.NS": ("HDFC Life", "Financials"),
    "HINDALCO.NS": ("Hindalco", "Metals"),
    "HINDUNILVR.NS": ("Hindustan Unilever", "Consumer"),
    "ICICIBANK.NS": ("ICICI Bank", "Banks"),
    "INDIGO.NS": ("InterGlobe Aviation IndiGo", "Consumer"),
    "INFY.NS": ("Infosys", "IT"),
    "ITC.NS": ("ITC", "Consumer"),
    "JIOFIN.NS": ("Jio Financial Services", "Financials"),
    "JSWSTEEL.NS": ("JSW Steel", "Metals"),
    "KOTAKBANK.NS": ("Kotak Mahindra Bank", "Banks"),
    "LT.NS": ("Larsen & Toubro", "Capital Goods"),
    "M&M.NS": ("Mahindra & Mahindra", "Auto"),
    "MARUTI.NS": ("Maruti Suzuki", "Auto"),
    "MAXHEALTH.NS": ("Max Healthcare", "Healthcare"),
    "NESTLEIND.NS": ("Nestle India", "Consumer"),
    "NTPC.NS": ("NTPC", "Energy"),
    "ONGC.NS": ("ONGC", "Energy"),
    "POWERGRID.NS": ("Power Grid", "Energy"),
    "RELIANCE.NS": ("Reliance Industries", "Energy"),
    "SBILIFE.NS": ("SBI Life Insurance", "Financials"),
    "SBIN.NS": ("State Bank of India", "Banks"),
    "SHRIRAMFIN.NS": ("Shriram Finance", "Financials"),
    "SUNPHARMA.NS": ("Sun Pharma", "Pharma"),
    "TATACONSUM.NS": ("Tata Consumer Products", "Consumer"),
    "TATASTEEL.NS": ("Tata Steel", "Metals"),
    "TCS.NS": ("Tata Consultancy Services", "IT"),
    "TECHM.NS": ("Tech Mahindra", "IT"),
    "TITAN.NS": ("Titan Company", "Consumer"),
    "TMPV.NS": ("Tata Motors Passenger Vehicles", "Auto"),
    "TRENT.NS": ("Trent", "Consumer"),
    "ULTRACEMCO.NS": ("UltraTech Cement", "Materials"),
    "WIPRO.NS": ("Wipro", "IT"),
}
DEFAULT_WATCHLIST = "\n".join(NIFTY50.keys())

FEATS_T = ["rsi", "ema_spread", "px_vs_ema20", "macd_h", "rvol", "ret1", "ret5", "ret20", "atr_pct"]
FEATS_R = ["b_spread", "b_ret20", "b_px", "rel20", "sec_rel"]
ALL_FEATS = FEATS_T + FEATS_R


# --------------------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------------------
def norm_ticker(s: str) -> str | None:
    s = s.strip().upper()
    if not s:
        return None
    if s.startswith("^") or "." in s:
        return s
    return s + ".NS"


def parse_watchlist(txt: str) -> tuple:
    seen, out = set(), []
    for raw in re.split(r"[\n,;\s]+", txt or ""):
        t = norm_ticker(raw)
        if t and t not in seen and t != BENCH:
            seen.add(t)
            out.append(t)
    return tuple(out[:60])


def name_of(t: str) -> str:
    return NIFTY50.get(t, (t.replace(".NS", ""), "Other"))[0]


def sector_of(t: str) -> str:
    return NIFTY50.get(t, (t, "Other"))[1]


def short(t: str) -> str:
    return t.replace(".NS", "")


def sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def now_ist() -> datetime:
    return datetime.now(IST)


def market_open_fraction() -> float | None:
    """Fraction of the NSE session elapsed (9:15-15:30 IST), None if closed."""
    n = now_ist()
    if n.weekday() >= 5:
        return None
    o = n.replace(hour=9, minute=15, second=0, microsecond=0)
    c = n.replace(hour=15, minute=30, second=0, microsecond=0)
    if o <= n <= c:
        return float(np.clip((n - o).total_seconds() / 60 / 375, 0.15, 1.0))
    return None


def show_df(df: pd.DataFrame, **kw):
    try:
        st.dataframe(df, width="stretch", hide_index=True, **kw)
    except TypeError:
        st.dataframe(df, use_container_width=True, hide_index=True, **kw)


def show_fig(fig: go.Figure):
    cfg = {"displayModeBar": False, "responsive": True}
    try:
        st.plotly_chart(fig, width="stretch", config=cfg)
    except TypeError:
        st.plotly_chart(fig, use_container_width=True, config=cfg)


# --------------------------------------------------------------------------------------
# Price data (yfinance) with synthetic demo fallback
# --------------------------------------------------------------------------------------
def _clean(df: pd.DataFrame | None) -> pd.DataFrame | None:
    cols = ["Open", "High", "Low", "Close", "Volume"]
    if df is None or len(df) == 0 or not all(c in df.columns for c in cols):
        return None
    df = df[cols].copy()
    df = df.dropna(subset=["Close"])
    for c in ["Open", "High", "Low"]:
        df[c] = df[c].fillna(df["Close"])
    df["Volume"] = df["Volume"].fillna(0)
    idx = pd.to_datetime(df.index)
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_localize(None)
    df.index = idx.normalize()
    df = df[~df.index.duplicated(keep="last")].sort_index()
    return df if len(df) >= 150 else None


def synth_prices(tickers: tuple, n: int = 1300) -> dict:
    """Deterministic synthetic OHLCV so the app runs out-of-the-box with no internet."""
    end = pd.Timestamp.now(tz=IST).tz_localize(None).normalize()
    idx = pd.bdate_range(end=end, periods=n)
    rng = np.random.default_rng(11)
    drift = np.repeat(rng.choice([0.0007, -0.0004, 0.0002], size=n // 100 + 1, p=[0.45, 0.25, 0.30]), 100)[:n]
    mkt = drift + rng.normal(0, 0.008, n)
    out = {}
    for t in tickers:
        r = np.random.default_rng(zlib.crc32(t.encode()))
        if t == BENCH:
            ret, base = mkt, 24000.0
        else:
            beta = r.uniform(0.7, 1.3)
            ret = beta * mkt + r.normal(0, r.uniform(0.008, 0.017), n)
            base = r.uniform(150, 4000)
        cum = np.cumsum(ret)
        close = base * np.exp(cum - cum[-1])
        openp = np.r_[close[0], close[:-1]] * (1 + r.normal(0, 0.003, n))
        hi = np.maximum(openp, close) * (1 + np.abs(r.normal(0, 0.006, n)))
        lo = np.minimum(openp, close) * (1 - np.abs(r.normal(0, 0.006, n)))
        vol = 0.0 if t == BENCH else r.uniform(5e5, 8e6)
        volume = vol * np.exp(r.normal(0, 0.35, n)) * (1 + 25 * np.abs(ret))
        out[t] = pd.DataFrame({"Open": openp, "High": hi, "Low": lo, "Close": close, "Volume": volume}, index=idx)
    return out


@st.cache_data(ttl=3600, show_spinner=False)
def load_prices(tickers: tuple, bucket: int, force_demo: bool) -> dict:
    """Download 5y daily bars for all tickers in one call. `bucket` busts the cache each refresh tick."""
    fetched = now_ist()
    data, failed = {}, []
    if not force_demo and yf is not None:
        try:
            raw = yf.download(
                list(tickers), period="5y", interval="1d", auto_adjust=True,
                group_by="ticker", threads=True, progress=False,
            )
        except Exception:
            raw = None
        if raw is not None and len(raw):
            multi = isinstance(raw.columns, pd.MultiIndex)
            for t in tickers:
                try:
                    d = _clean(raw[t] if multi else raw)
                except Exception:
                    d = None
                if d is None:
                    failed.append(t)
                else:
                    data[t] = d
    n_real = len([t for t in data if t != BENCH])
    demo = force_demo or n_real == 0
    if demo:
        data, failed = synth_prices(tickers), []
    return {"data": data, "failed": failed, "demo": demo, "fetched": fetched}


@st.cache_data(ttl=60, show_spinner=False)
def load_intraday(ticker: str, interval: str = "15m", period: str = "5d") -> pd.DataFrame | None:
    if yf is None:
        return None
    try:
        df = yf.Ticker(ticker).history(period=period, interval=interval, auto_adjust=True)
        if df is None or df.empty:
            return None
        df = df[["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Close"])
        idx = pd.to_datetime(df.index)
        if getattr(idx, "tz", None) is not None:
            idx = idx.tz_convert(IST).tz_localize(None)
        df.index = idx
        return df
    except Exception:
        return None


# --------------------------------------------------------------------------------------
# Technical features + rule-based layer scores
# --------------------------------------------------------------------------------------
def ema(s: pd.Series, span: int) -> pd.Series:
    return s.ewm(span=span, adjust=False, min_periods=span).mean()


def rsi14(close: pd.Series, n: int = 14) -> pd.Series:
    d = close.diff()
    up, dn = d.clip(lower=0), -d.clip(upper=0)
    ru = up.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    rd = dn.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    return 100 - 100 / (1 + ru / (rd + 1e-12))


def tech_features(df: pd.DataFrame) -> pd.DataFrame:
    c, h, l, v = df["Close"], df["High"], df["Low"], df["Volume"]
    f = pd.DataFrame(index=df.index)
    f["close"], f["volume"] = c, v
    f["rsi"] = rsi14(c)
    e20, e50 = ema(c, 20), ema(c, 50)
    f["ema20"], f["ema50"] = e20, e50
    f["ema_spread"] = (e20 - e50) / e50
    f["px_vs_ema20"] = c / e20 - 1
    macd = ema(c, 12) - ema(c, 26)
    f["macd_h"] = (macd - macd.ewm(span=9, adjust=False, min_periods=9).mean()) / c
    avgv = v.rolling(20).mean().shift(1)
    f["rvol"] = (v / avgv.replace(0, np.nan)).replace([np.inf, -np.inf], np.nan).fillna(1.0).clip(0, 6)
    f["ret1"], f["ret5"], f["ret20"] = c.pct_change(), c.pct_change(5), c.pct_change(20)
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    f["atr_pct"] = tr.rolling(14).mean() / c
    return f


def build_panel(prices: dict, bench_df: pd.DataFrame, H: int, T: float) -> pd.DataFrame:
    """Long panel (date x ticker) of features + forward-return labels. No look-ahead in features."""
    bf = tech_features(bench_df)
    bench = pd.DataFrame(
        {
            "b_spread": bf["ema_spread"], "b_ret20": bf["ret20"], "b_px": bf["px_vs_ema20"],
            "b_close": bf["close"], "b_ema20": bf["ema20"], "b_ema50": bf["ema50"],
        }
    )
    feats = {t: tech_features(df) for t, df in prices.items()}
    ret20 = pd.DataFrame({t: f["ret20"] for t, f in feats.items()})
    sec_members: dict[str, list] = {}
    for t in feats:
        sec_members.setdefault(sector_of(t), []).append(t)
    sec_ret = {s: (ret20[m].mean(axis=1) if len(m) >= 2 else None) for s, m in sec_members.items()}
    rows = []
    for t, f in feats.items():
        d = f.join(bench.reindex(f.index).ffill(), how="left")
        d["rel20"] = d["ret20"] - d["b_ret20"]
        sr = sec_ret.get(sector_of(t))
        d["sec_rel"] = (sr.reindex(d.index) - d["b_ret20"]).fillna(0) if sr is not None else 0.0
        d["fwd"] = d["close"].shift(-H) / d["close"] - 1
        d["y"] = np.where(d["fwd"] >= T, 1.0, np.where(d["fwd"] <= -T, 0.0, np.nan))
        d["ticker"] = t
        rows.append(d)
    panel = pd.concat(rows)
    panel.index.name = "date"
    return panel


def tech_score(rsi_, spread, pxe, macd_h, rvol, ret1):
    """Transparent rule-based technical score in (0,1)."""
    f_rsi = np.clip(np.where(rsi_ > 70, 1 - (rsi_ - 70) / 15, np.where(rsi_ < 30, -1 + (30 - rsi_) / 15, (rsi_ - 50) / 20)), -1, 1)
    f_trend = 0.7 * np.tanh(spread * 40) + 0.3 * np.tanh(pxe * 25)
    f_macd = np.tanh(macd_h * 400)
    direction = np.sign(0.5 * f_trend + 0.5 * f_macd)
    f_vol = np.tanh(0.9 * (rvol - 1)) * direction
    raw = 0.25 * f_rsi + 0.30 * f_trend + 0.25 * f_macd + 0.20 * f_vol
    return sig(2.4 * raw)


def regime_score(b_spread, b_ret20, sec_rel):
    f_b = 0.6 * np.tanh(b_spread * 40) + 0.4 * np.tanh(b_ret20 * 8)
    f_s = np.tanh(sec_rel * 10)
    return sig(2.2 * (0.7 * f_b + 0.3 * f_s))


# --------------------------------------------------------------------------------------
# ML: calibrated models, walk-forward backtest
# --------------------------------------------------------------------------------------
def make_base_model(kind: str):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    if kind.startswith("LightGBM"):
        try:
            import lightgbm as lgb

            return lgb.LGBMClassifier(
                n_estimators=150, learning_rate=0.04, num_leaves=15, min_child_samples=80,
                subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=5.0, verbose=-1,
            )
        except Exception:
            from sklearn.ensemble import HistGradientBoostingClassifier

            return HistGradientBoostingClassifier(max_depth=4, learning_rate=0.05, max_iter=150, l2_regularization=5.0)
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=500))


def fit_calibrated(X: np.ndarray, y: np.ndarray, kind: str):
    """Time-ordered calibration (X must be sorted by date)."""
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.model_selection import TimeSeriesSplit

    method = "isotonic" if len(y) >= 4000 else "sigmoid"
    clf = CalibratedClassifierCV(make_base_model(kind), method=method, cv=TimeSeriesSplit(n_splits=3))
    clf.fit(X, y)
    return clf


@st.cache_resource(ttl=6 * 3600, show_spinner=False)
def get_live_models(tickers: tuple, kind: str, H: int, T: float, day_key: str, _panel: pd.DataFrame):
    """Fit the Technical and Regime calibrated models on all labelled history."""
    try:
        lab = _panel.dropna(subset=ALL_FEATS + ["y"]).sort_index()
        if len(lab) < 800 or lab["y"].nunique() < 2:
            return None
        return {
            "tech": fit_calibrated(lab[FEATS_T].values, lab["y"].values, kind),
            "reg": fit_calibrated(lab[FEATS_R].values, lab["y"].values, kind),
            "n": int(len(lab)),
        }
    except Exception:
        return None


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def run_walk_forward(tickers: tuple, kind: str, H: int, T: float, day_key: str, _prices: dict, _bench: pd.DataFrame) -> pd.DataFrame:
    """Expanding-window walk-forward with an H-day embargo. Returns out-of-sample predictions."""
    panel = build_panel(_prices, _bench, H, T)
    lab = panel.dropna(subset=ALL_FEATS)
    dates = np.sort(lab.index.unique())
    n = len(dates)
    min_train = min(250, n // 3)
    test_dates = dates[min_train + H:]
    out = []
    for blk in np.array_split(test_dates, 5):
        if len(blk) == 0:
            continue
        i = int(np.searchsorted(dates, blk[0]))
        cutoff = dates[max(i - H - 1, 0)]
        tr = lab[(lab.index <= cutoff) & lab["y"].notna()].sort_index()
        te = lab[(lab.index >= blk[0]) & (lab.index <= blk[-1]) & lab["fwd"].notna()]
        if len(tr) < 800 or tr["y"].nunique() < 2 or len(te) == 0:
            continue
        mt = fit_calibrated(tr[FEATS_T].values, tr["y"].values, kind)
        mr = fit_calibrated(tr[FEATS_R].values, tr["y"].values, kind)
        o = te[["ticker", "fwd", "y"]].copy()
        o["p_t"] = mt.predict_proba(te[FEATS_T].values)[:, 1]
        o["p_r"] = mr.predict_proba(te[FEATS_R].values)[:, 1]
        out.append(o)
    if not out:
        return pd.DataFrame()
    oos = pd.concat(out)
    oos["p"] = (W_TECH * oos["p_t"] + W_REG * oos["p_r"]) / (W_TECH + W_REG)
    return oos


def trade_stats(oos: pd.DataFrame, thr: float, T: float) -> dict:
    """Stats for flagged signals: long when p>=thr, short/avoid when p<=1-thr. Costs deducted."""
    L, S = oos[oos["p"] >= thr], oos[oos["p"] <= 1 - thr]
    rets = pd.concat([L["fwd"], -S["fwd"]]) - COST
    n = len(rets)
    if n == 0:
        return {"n": 0, "strict": np.nan, "win": np.nan, "avg": np.nan, "pf": np.nan, "nL": 0, "nS": 0}
    strict = np.r_[(L["fwd"] >= T).values, (S["fwd"] <= -T).values].mean()
    gains, loss = rets[rets > 0].sum(), -rets[rets < 0].sum()
    return {
        "n": n, "nL": len(L), "nS": len(S), "strict": float(strict), "win": float((rets > 0).mean()),
        "avg": float(rets.mean()), "pf": float(gains / loss) if loss > 0 else np.inf,
    }


def summarize_oos(oos: pd.DataFrame) -> dict:
    from sklearn.metrics import accuracy_score, brier_score_loss, roc_auc_score

    dec = oos.dropna(subset=["y"])
    res = {"n_all": len(oos), "n_dec": len(dec), "base": float(dec["y"].mean()) if len(dec) else np.nan, "pmax": float(oos["p"].max()), "pmin": float(oos["p"].min())}
    try:
        res["auc"] = float(roc_auc_score(dec["y"], dec["p"]))
        res["brier"] = float(brier_score_loss(dec["y"], dec["p"]))
        res["acc"] = float(accuracy_score(dec["y"], dec["p"] >= 0.5))
    except Exception:
        res["auc"] = res["brier"] = res["acc"] = np.nan
    try:
        q = pd.qcut(dec["p"], 8, duplicates="drop")
        cal = dec.groupby(q, observed=True).agg(pred=("p", "mean"), obs=("y", "mean"), n=("y", "size")).reset_index(drop=True)
    except Exception:
        cal = pd.DataFrame(columns=["pred", "obs", "n"])
    res["cal"] = cal
    return res


def make_bench_from_stocks(prices: dict) -> pd.DataFrame:
    rets = pd.DataFrame({t: df["Close"].pct_change() for t, df in prices.items()}).mean(axis=1).fillna(0)
    close = 1000 * (1 + rets).cumprod()
    return pd.DataFrame({"Open": close, "High": close, "Low": close, "Close": close, "Volume": 0.0})


# --------------------------------------------------------------------------------------
# News (RSS / NewsAPI / demo) + sentiment (FinBERT or lexicon)
# --------------------------------------------------------------------------------------
UA = {"User-Agent": "Mozilla/5.0 (compatible; NSEDashboard/1.0)"}
MACRO_QUERIES = ["Nifty Sensex market today", "RBI inflation India economy", "FII DII flows India stocks", "crude oil rupee dollar India"]


def utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def _gnews(query: str, limit: int = 12) -> list:
    if feedparser is None:
        return []
    url = f"https://news.google.com/rss/search?q={quote_plus(query + ' when:7d')}&hl=en-IN&gl=IN&ceid=IN:en"
    r = requests.get(url, headers=UA, timeout=6)
    r.raise_for_status()
    feed = feedparser.parse(r.content)
    items = []
    for e in feed.entries[:limit]:
        title = html.unescape(re.sub(r"\s+-\s+[^-]+$", "", e.get("title", ""))).strip()
        try:
            ts = datetime(*e.published_parsed[:6])
        except Exception:
            ts = utcnow()
        try:
            src = e.source.title
        except Exception:
            src = "Google News"
        if title:
            items.append({"title": title, "source": src, "time": ts, "link": e.get("link", "")})
    return items


def _newsapi(query: str, key: str, limit: int = 12) -> list:
    r = requests.get(
        "https://newsapi.org/v2/everything",
        params={"q": query, "language": "en", "sortBy": "publishedAt", "pageSize": limit, "apiKey": key},
        timeout=8,
    )
    r.raise_for_status()
    items = []
    for a in r.json().get("articles", []):
        try:
            ts = datetime.strptime(a["publishedAt"][:19], "%Y-%m-%dT%H:%M:%S")
        except Exception:
            ts = utcnow()
        items.append({"title": a.get("title", "").strip(), "source": (a.get("source") or {}).get("name", "NewsAPI"), "time": ts, "link": a.get("url", "")})
    return [i for i in items if i["title"]]


def _fetch_one(query: str, key: str) -> list:
    try:
        return _newsapi(query, key) if key else _gnews(query)
    except Exception:
        return []


BULL_T = [
    "{n} posts strong quarterly profit, beats Street estimates",
    "Brokerages raise target price on {n} after robust order inflow",
    "{n} shares surge as FIIs increase stake",
    "{n} announces capacity expansion, outlook upgraded",
    "Analysts upbeat on {n} amid margin improvement",
]
BEAR_T = [
    "{n} misses earnings estimates as margins shrink",
    "Brokerage downgrades {n} on weak demand outlook",
    "{n} shares slide after regulatory probe report",
    "FIIs trim stake in {n} amid valuation concerns",
    "{n} faces headwinds as input costs rise",
]
NEUT_T = [
    "{n} to hold board meeting next week",
    "{n} announces AGM date",
    "{n} stock trades flat ahead of results",
    "{n} appoints new chief financial officer",
]
MACRO_DEMO = [
    "Sensex, Nifty edge higher as FII inflows return",
    "RBI holds repo rate, signals stable inflation outlook",
    "Crude oil prices ease, rupee steadies against dollar",
    "Global cues mixed ahead of US Fed meeting",
    "India GDP growth outlook upgraded by economists",
    "Markets volatile as geopolitical concerns weigh on sentiment",
]


def demo_news(ticker: str) -> list:
    seed = zlib.crc32((ticker + utcnow().strftime("%Y-%m-%d")).encode())
    r = np.random.default_rng(seed)
    bias = r.uniform(-1, 1)
    pb, pr = 0.33 + 0.25 * bias, 0.33 - 0.25 * bias
    n = name_of(ticker)
    items = []
    for _ in range(6):
        u = r.random()
        pool = BULL_T if u < pb else BEAR_T if u < pb + pr else NEUT_T
        items.append({
            "title": pool[r.integers(len(pool))].format(n=n), "source": "Demo Wire",
            "time": utcnow() - pd.Timedelta(hours=float(r.uniform(1, 72))), "link": "",
        })
    return items


def demo_macro() -> list:
    seed = zlib.crc32(("macro" + utcnow().strftime("%Y-%m-%d")).encode())
    r = np.random.default_rng(seed)
    pick = r.choice(len(MACRO_DEMO), size=4, replace=False)
    return [{"title": MACRO_DEMO[i], "source": "Demo Wire", "time": utcnow() - pd.Timedelta(hours=float(r.uniform(1, 48))), "link": ""} for i in pick]


@st.cache_data(ttl=900, show_spinner=False)
def fetch_all_news(tickers: tuple, newsapi_key: str, force_demo: bool, bucket: int) -> dict:
    stock, macro, mode = {}, [], "demo"
    if not force_demo and feedparser is not None:
        with ThreadPoolExecutor(max_workers=8) as ex:
            futs = {t: ex.submit(_fetch_one, f"{name_of(t)} NSE stock", newsapi_key) for t in tickers}
            mfuts = [ex.submit(_fetch_one, q, newsapi_key) for q in MACRO_QUERIES]
            stock = {t: f.result() for t, f in futs.items()}
            for f in mfuts:
                macro += f.result()
        if sum(len(v) for v in stock.values()) + len(macro) > 0:
            mode = "live"
    if mode == "demo":
        stock = {t: demo_news(t) for t in tickers}
        macro = demo_macro()
    seen, uniq = set(), []
    for it in macro:
        if it["title"] not in seen:
            seen.add(it["title"])
            uniq.append(it)
    return {"stock": stock, "macro": uniq, "mode": mode}


LEX = {
    # bullish
    "beat": 1.0, "surge": 1.2, "jump": 1.0, "rall": 1.0, "gain": 0.8, "upgrade": 1.2, "outperform": 1.0,
    "record": 0.8, "strong": 0.8, "robust": 0.9, "profit": 0.6, "growth": 0.6, "rise": 0.6, "rises": 0.6,
    "soar": 1.2, "buy": 0.7, "bullish": 1.2, "boost": 0.8, "expansion": 0.7, "win": 0.7, "dividend": 0.5,
    "bonus": 0.5, "upbeat": 1.0, "raise": 0.6, "positive": 0.7, "optimis": 0.8, "recover": 0.7, "rebound": 0.8,
    "inflow": 0.6, "easing": 0.4, "ease": 0.4, "stable": 0.3, "improv": 0.7,
    # bearish
    "miss": -1.0, "plunge": -1.3, "slump": -1.2, "slide": -1.0, "fall": -0.8, "drop": -0.8, "downgrade": -1.2,
    "underperform": -1.0, "weak": -0.9, "loss": -0.9, "probe": -1.0, "fraud": -1.5, "penalt": -0.9, "fine": -0.5,
    "decline": -0.8, "cut": -0.6, "selloff": -1.2, "sell-off": -1.2, "bearish": -1.2, "concern": -0.7,
    "risk": -0.5, "warning": -0.9, "default": -1.3, "resign": -0.8, "lawsuit": -0.9, "slowdown": -0.9,
    "crash": -1.4, "tumble": -1.2, "tank": -1.1, "headwind": -0.8, "halt": -0.7, "ban": -0.8, "raid": -1.0,
    "volatile": -0.5, "outflow": -0.6, "trim": -0.5, "shrink": -0.8, "geopolitical": -0.4,
}
NEGATORS = {"not", "no", "never", "without", "fails", "fail", "unlikely"}


def lex_sentiment(text: str) -> dict:
    toks = re.findall(r"[a-z\-']+", text.lower())
    s, hits = 0.0, 0
    for i, tk in enumerate(toks):
        w = 0.0
        for stem, val in LEX.items():
            if tk.startswith(stem):
                w = val
                break
        if w:
            if any(x in NEGATORS for x in toks[max(0, i - 2):i]):
                w = -0.8 * w
            s += w
            hits += 1
    if hits == 0 or abs(s) < 0.5:
        return {"label": "Neutral", "conf": 0.6, "signed": 0.0}
    conf = float(min(0.95, 0.55 + 0.12 * abs(s)))
    return {"label": "Bullish" if s > 0 else "Bearish", "conf": conf, "signed": float(np.sign(s) * conf)}


@st.cache_resource(show_spinner=False)
def load_finbert():
    try:
        from transformers import pipeline

        return pipeline("text-classification", model="ProsusAI/finbert", top_k=None, truncation=True, max_length=128)
    except Exception:
        return None


@st.cache_data(ttl=3600, show_spinner=False)
def score_headlines(titles: tuple, use_finbert: bool) -> tuple[dict, str]:
    """Return ({title: {label, conf, signed}}, engine_name)."""
    out: dict = {}
    engine = "Finance lexicon"
    pipe = load_finbert() if use_finbert else None
    if pipe is not None and titles:
        try:
            res = pipe(list(titles), batch_size=16)
            for t, r in zip(titles, res):
                p = {d["label"].lower(): d["score"] for d in r}
                pos, neg, neu = p.get("positive", 0), p.get("negative", 0), p.get("neutral", 0)
                lab = max([("Bullish", pos), ("Bearish", neg), ("Neutral", neu)], key=lambda x: x[1])
                out[t] = {"label": lab[0], "conf": float(lab[1]), "signed": float(pos - neg)}
            engine = "FinBERT"
        except Exception:
            out = {}
    if not out:
        out = {t: lex_sentiment(t) for t in titles}
    return out, engine


def aggregate_news(items: list, sents: dict) -> tuple[float, str, int]:
    """Recency-weighted net sentiment in [-1,1], top catalyst headline, headline count."""
    if not items:
        return 0.0, "No recent headlines", 0
    now = utcnow()
    w = np.array([0.5 ** (max((now - it["time"]).total_seconds() / 3600, 0) / 36) for it in items])
    sg = np.array([sents[it["title"]]["signed"] for it in items])
    net = float((w * sg).sum() / w.sum())
    k = int(np.argmax(w * np.abs(sg)))
    emoji = {"Bullish": "🟢", "Bearish": "🔴", "Neutral": "⚪"}[sents[items[k]["title"]]["label"]]
    return net, f"{emoji} {items[k]['title']}", len(items)


def news_to_prob(net: float) -> float:
    return float(0.5 + 0.5 * np.clip(1.6 * net, -1, 1))


# --------------------------------------------------------------------------------------
# Scenario text (rule-based, optional LLM polish)
# --------------------------------------------------------------------------------------
@st.cache_data(ttl=1800, show_spinner=False)
def llm_scenario(api_key: str, model: str, context: str) -> str | None:
    try:
        r = requests.post(
            "https://api.anthropic.com/v1/messages",
            headers={"x-api-key": api_key, "anthropic-version": "2023-06-01", "content-type": "application/json"},
            json={
                "model": model, "max_tokens": 260,
                "messages": [{"role": "user", "content": "You are a markets analyst. In 3 concise sentences, summarise today's Indian equity market scenario for swing traders from this data. No advice, no hype.\n\n" + context}],
            },
            timeout=25,
        )
        r.raise_for_status()
        return r.json()["content"][0]["text"].strip()
    except Exception:
        return None


def bench_status(bench_df: pd.DataFrame) -> dict:
    f = tech_features(bench_df).dropna(subset=["ema50"]).iloc[-1]
    prev = bench_df["Close"].iloc[-2] if len(bench_df) > 1 else f["close"]
    up = f["close"] > f["ema50"] and f["ema20"] > f["ema50"]
    down = f["close"] < f["ema50"] and f["ema20"] < f["ema50"]
    return {
        "close": float(f["close"]), "chg": float((f["close"] / prev - 1) * 100), "rsi": float(f["rsi"]),
        "trend": "UPTREND" if up else "DOWNTREND" if down else "SIDEWAYS", "down": bool(down),
        "ret20": float(f["ret20"] * 100),
    }


def build_scenario(bs: dict, breadth: float, macro_net: float, stock_net: float, n_up: int, n_dn: int, macro_head: str) -> str:
    def tone(x):
        return "bullish" if x > 0.15 else "mildly bullish" if x > 0.04 else "bearish" if x < -0.15 else "mildly bearish" if x < -0.04 else "neutral"

    trend_txt = {"UPTREND": "trading above its 50-EMA with a rising 20/50 EMA structure", "DOWNTREND": "trading below a falling 50-EMA, a broad downtrend", "SIDEWAYS": "range-bound around its 50-EMA"}[bs["trend"]]
    s = (
        f"Nifty 50 is {trend_txt} ({bs['chg']:+.2f}% today, {bs['ret20']:+.1f}% over 20 days). "
        f"{breadth:.0f}% of the watchlist is above its 20-EMA. Macro headlines read {tone(macro_net)}; stock-level news is {tone(stock_net)}. "
        f"{n_up} stock(s) flagged STRONG RISE and {n_dn} STRONG FALL at the current threshold."
    )
    if bs["down"]:
        s += " Bullish probabilities are dampened while the benchmark is in a downtrend."
    if macro_head:
        s += f" Lead macro headline: {macro_head}"
    return s


# --------------------------------------------------------------------------------------
# Charts
# --------------------------------------------------------------------------------------
def candle_fig(df: pd.DataFrame, title: str, intraday: bool) -> go.Figure:
    d = df.tail(90 if not intraday else 260).copy()
    full = df["Close"]
    d["e20"], d["e50"] = ema(full, 20).reindex(d.index), ema(full, 50).reindex(d.index)
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.74, 0.26], vertical_spacing=0.03)
    x = d.index.strftime("%d %b %H:%M") if intraday else d.index
    fig.add_trace(go.Candlestick(x=x, open=d["Open"], high=d["High"], low=d["Low"], close=d["Close"], name="Price",
                                 increasing_line_color="#16a34a", decreasing_line_color="#dc2626"), row=1, col=1)
    fig.add_trace(go.Scatter(x=x, y=d["e20"], name="EMA 20", line=dict(color="#2563eb", width=1.5)), row=1, col=1)
    fig.add_trace(go.Scatter(x=x, y=d["e50"], name="EMA 50", line=dict(color="#f59e0b", width=1.5)), row=1, col=1)
    colors = np.where(d["Close"] >= d["Open"], "#16a34a", "#dc2626")
    fig.add_trace(go.Bar(x=x, y=d["Volume"], name="Volume", marker_color=colors, opacity=0.7), row=2, col=1)
    fig.update_layout(
        title=dict(text=title, font=dict(size=14)), height=520, margin=dict(l=8, r=8, t=40, b=8),
        xaxis_rangeslider_visible=False, legend=dict(orientation="h", y=1.08, x=0), hovermode="x unified",
    )
    if intraday:
        fig.update_xaxes(type="category", nticks=6)
    return fig


def attribution_fig(row: pd.Series) -> go.Figure:
    labels = ["News & Macro (40%)", "Technical (35%)", "Regime (25%)"]
    vals = [row["c_news"], row["c_tech"], row["c_reg"]]
    if abs(row["c_pen"]) > 0.05:
        labels.append("Downtrend penalty")
        vals.append(row["c_pen"])
    fig = go.Figure(go.Bar(x=vals, y=labels, orientation="h", marker_color=["#16a34a" if v >= 0 else "#dc2626" for v in vals],
                           text=[f"{v:+.1f} pts" for v in vals], textposition="outside"))
    fig.update_layout(
        title=dict(text=f"Contribution to probability (pts vs 50% baseline)  ->  final {row['p']*100:.1f}%", font=dict(size=13)),
        height=260, margin=dict(l=8, r=40, t=40, b=8), yaxis=dict(autorange="reversed"),
    )
    return fig


def calibration_fig(cal: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    lo = min(0.3, cal["pred"].min() - 0.03) if len(cal) else 0.3
    hi = max(0.7, cal["pred"].max() + 0.03) if len(cal) else 0.7
    fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", name="Perfect calibration", line=dict(dash="dash", color="gray")))
    if len(cal):
        fig.add_trace(go.Scatter(x=cal["pred"], y=cal["obs"], mode="lines+markers", name="Model (out-of-sample)",
                                 marker=dict(size=np.clip(cal["n"] / cal["n"].max() * 18 + 6, 6, 24), color="#2563eb"),
                                 text=[f"n={int(n)}" for n in cal["n"]]))
    fig.update_layout(
        title=dict(text="Calibration curve: predicted vs actual hit-rate", font=dict(size=14)), height=380,
        margin=dict(l=8, r=8, t=40, b=8), xaxis_title="Predicted P(Rise)", yaxis_title="Observed rise frequency",
        legend=dict(orientation="h", y=-0.25),
    )
    return fig


# --------------------------------------------------------------------------------------
# Main app
# --------------------------------------------------------------------------------------
def main():
    ss = st.session_state
    ss.setdefault("watch_txt", DEFAULT_WATCHLIST)
    ss.setdefault("nonce", 0)

    # ---------------- Sidebar ----------------
    with st.sidebar:
        st.header("⚙️ Controls")
        st.text_area("Watchlist (one NSE symbol per line; .NS added automatically)", key="watch_txt", height=170)
        st.button("Reset to Nifty 50", on_click=lambda: ss.__setitem__("watch_txt", DEFAULT_WATCHLIST))
        thr_pct = st.slider("Conviction threshold (%)", 55, 90, 70, 1,
                            help="STRONG RISE if probability >= threshold, STRONG FALL if <= 100 - threshold, otherwise NOISE / HOLD.")
        refresh_label = st.selectbox("Auto-refresh interval", ["Off", "1 min", "2 min", "5 min", "10 min", "15 min"], index=3)
        H = st.slider("Prediction horizon (trading days)", 3, 10, 5)
        T_pct = st.slider("Target move (%)", 1.0, 5.0, 2.0, 0.5, help="Rise = forward return >= +target, Fall = <= -target. Models learn P(Rise | decisive move).")
        kind = st.selectbox("Calibrated model", ["Logistic Regression", "LightGBM"])
        mode = st.radio("Probability mode", ["Calibrated ML (honest)", "Rule-based (more decisive, uncalibrated)"],
                        help="Calibrated mode uses historically-validated models. Rule mode uses transparent indicator rules - flashier, but not validated.")
        use_finbert = st.checkbox("Use FinBERT (needs transformers + torch)", value=False)
        force_demo = st.checkbox("Force demo mode (synthetic data)", value=False)
        with st.expander("Optional API keys"):
            newsapi_key = st.text_input("NewsAPI key", type="password", value=os.environ.get("NEWSAPI_KEY", ""))
            llm_key = st.text_input("Anthropic API key (scenario summary)", type="password", value=os.environ.get("ANTHROPIC_API_KEY", ""))
            llm_model = st.text_input("LLM model", value="claude-sonnet-5-5")
        if st.button("🔄 Refresh now"):
            ss["nonce"] += 1
            st.cache_data.clear()
        run_bt = st.button("📊 Run Historical Backtest & Show Win-Rate", type="primary")
        st.caption("Educational tool - not investment advice.")

    thr, T = thr_pct / 100.0, T_pct / 100.0
    refresh_s = {"Off": 0, "1 min": 60, "2 min": 120, "5 min": 300, "10 min": 600, "15 min": 900}[refresh_label]
    if refresh_s and st_autorefresh is not None:
        st_autorefresh(interval=refresh_s * 1000, key="autorefresh")
    bucket = (int(time.time() // refresh_s) if refresh_s else 0) + ss["nonce"] * 100000

    tickers = parse_watchlist(ss["watch_txt"])
    if not tickers:
        st.warning("Add at least one ticker to the watchlist (sidebar).")
        return

    st.title("📈 NSE Swing Probability Dashboard")

    # ---------------- Data ----------------
    with st.spinner("Loading market data..."):
        pdata = load_prices(tickers + (BENCH,), bucket, force_demo)
    demo = pdata["demo"]
    prices = {t: df for t, df in pdata["data"].items() if t != BENCH}
    if not prices:
        st.error("No price data could be loaded for these tickers. Check the symbols or enable demo mode.")
        return
    bench_df = pdata["data"].get(BENCH)
    if bench_df is None:
        bench_df = make_bench_from_stocks(prices)
    tick_ok = tuple(prices.keys())

    panel = build_panel(prices, bench_df, H, T)
    lab = panel.dropna(subset=ALL_FEATS)
    last = lab.groupby("ticker").tail(1).reset_index().set_index("ticker")
    if last.empty:
        st.error("Not enough history to compute indicators.")
        return

    # live RVOL projection for a partially-formed session
    frac = market_open_fraction()
    if frac is not None and not demo:
        today = pd.Timestamp(now_ist().date())
        m = last["date"] == today
        last.loc[m, "rvol"] = (last.loc[m, "rvol"] / frac).clip(0, 6)

    models = None
    if mode.startswith("Calibrated"):
        with st.spinner("Fitting calibrated models (cached for 6h)..."):
            models = get_live_models(tick_ok, kind, H, T, now_ist().strftime("%Y-%m-%d"), panel)

    # ---------------- News + sentiment ----------------
    with st.spinner("Fetching news & scoring sentiment..."):
        news = fetch_all_news(tick_ok, newsapi_key.strip(), force_demo or demo, bucket)
        titles = tuple(sorted({it["title"] for v in news["stock"].values() for it in v} | {it["title"] for it in news["macro"]}))
        sents, engine = score_headlines(titles, use_finbert)

    macro_net, macro_head, _ = aggregate_news(news["macro"], sents)
    s_macro = news_to_prob(macro_net)

    # ---------------- Scoring ----------------
    rule_t = tech_score(last["rsi"].values, last["ema_spread"].values, last["px_vs_ema20"].values, last["macd_h"].values, last["rvol"].values, last["ret1"].values)
    rule_r = regime_score(last["b_spread"].values, last["b_ret20"].values, last["sec_rel"].values)
    if models is not None:
        p_t = models["tech"].predict_proba(last[FEATS_T].values)[:, 1]
        p_r = models["reg"].predict_proba(last[FEATS_R].values)[:, 1]
        layer_src = "Calibrated ML"
    else:
        p_t, p_r, layer_src = rule_t, rule_r, "Rule-based"

    bs = bench_status(bench_df)
    news_rows = {t: aggregate_news(news["stock"].get(t, []), sents) for t in last.index}
    s_stock = np.array([news_to_prob(news_rows[t][0]) for t in last.index])
    s_news = 0.75 * s_stock + 0.25 * s_macro
    raw = W_NEWS * s_news + W_TECH * p_t + W_REG * p_r
    p = np.where(bs["down"] & (raw > 0.5), 0.5 + (raw - 0.5) * 0.6, raw)

    df = pd.DataFrame({
        "ticker": last.index, "name": [name_of(t) for t in last.index], "sector": [sector_of(t) for t in last.index],
        "price": last["close"].values, "chg": last["ret1"].values * 100, "rsi": last["rsi"].values, "rvol": last["rvol"].values,
        "macd_h": last["macd_h"].values * 100, "ema_spread": last["ema_spread"].values * 100,
        "s_news": s_news, "p_tech": p_t, "p_reg": p_r, "rule_t": rule_t, "rule_r": rule_r, "p": p,
        "c_news": W_NEWS * (s_news - 0.5) * 100, "c_tech": W_TECH * (p_t - 0.5) * 100, "c_reg": W_REG * (p_r - 0.5) * 100,
        "c_pen": (p - raw) * 100,
        "catalyst": [news_rows[t][1] for t in last.index], "n_news": [news_rows[t][2] for t in last.index],
    }).set_index("ticker", drop=False)
    df["signal"] = np.where(df["p"] >= thr, "🟢 STRONG RISE", np.where(df["p"] <= 1 - thr, "🔴 STRONG FALL", "⚪ NOISE / HOLD"))
    n_up, n_dn = int((df["p"] >= thr).sum()), int((df["p"] <= 1 - thr).sum())

    breadth = float((last["px_vs_ema20"] > 0).mean() * 100)
    stock_net = float(np.mean([news_rows[t][0] for t in last.index]))
    scenario = build_scenario(bs, breadth, macro_net, stock_net, n_up, n_dn, macro_head.split(" ", 1)[-1] if macro_head else "")
    if llm_key.strip():
        ctx = f"Benchmark: {bs}\nBreadth above EMA20: {breadth:.0f}%\nMacro net sentiment: {macro_net:+.2f}\nStock news net: {stock_net:+.2f}\nMacro headlines: " + " | ".join(i["title"] for i in news["macro"][:8])
        polished = llm_scenario(llm_key.strip(), llm_model.strip(), ctx)
        if polished:
            scenario = polished

    # ---------------- Banner ----------------
    badge_cls = {"UPTREND": "b-up", "DOWNTREND": "b-down", "SIDEWAYS": "b-side"}[bs["trend"]]
    mkt = "OPEN" if frac is not None else "CLOSED"
    data_badge = '<span class="badge b-demo">DEMO DATA</span>' if demo else '<span class="badge b-up">LIVE DATA</span>'
    news_badge = '<span class="badge b-demo">DEMO NEWS</span>' if news["mode"] == "demo" else '<span class="badge b-up">LIVE NEWS</span>'
    chg_col = "#16a34a" if bs["chg"] >= 0 else "#dc2626"
    st.markdown(
        f"""
<div class="banner">
  <div class="card wide"><h4>Daily market scenario</h4><div class="small">{html.escape(scenario)}</div></div>
  <div class="card"><h4>Benchmark - Nifty 50</h4>
     <div class="big">{bs['close']:,.0f} <span style="color:{chg_col};font-size:1rem">{bs['chg']:+.2f}%</span></div>
     <div class="small"><span class="badge {badge_cls}">{bs['trend']}</span> RSI {bs['rsi']:.0f}</div></div>
  <div class="card"><h4>Last updated</h4>
     <div class="big">{pdata['fetched'].strftime('%H:%M:%S')} IST</div>
     <div class="small">Market {mkt} - {data_badge} {news_badge}<br/>Sentiment: {engine} - Layers: {layer_src}</div></div>
</div>""",
        unsafe_allow_html=True,
    )
    if demo:
        st.info("Demo mode: prices are synthetic (no internet / Yahoo unreachable, or demo forced). Probabilities here are illustrative only.")
    if pdata["failed"]:
        st.caption("Skipped (no data): " + ", ".join(short(t) for t in pdata["failed"]))

    tab1, tab2, tab3 = st.tabs(["🏆 High-Conviction Movers", "🔍 Stock Deep-Dive", "🎯 Model Accuracy & Calibration"])

    # ---------------- Tab 1 ----------------
    with tab1:
        c1, c2, c3 = st.columns(3)
        c1.metric("STRONG RISE", n_up)
        c2.metric("STRONG FALL", n_dn)
        c3.metric("Watchlist scanned", len(df))
        if n_up + n_dn == 0:
            st.info(f"No stock crosses the {thr_pct}% / {100-thr_pct}% conviction bar. That is normal: honest 5-day probabilities rarely exceed 60-65%. Lower the threshold slider, or use the ranked lists below.")

        cfg = {
            "Prob %": st.column_config.ProgressColumn("Prob %", min_value=0, max_value=100, format="%.1f"),
            "Chg %": st.column_config.NumberColumn("Chg %", format="%+.2f"),
            "RVOL": st.column_config.NumberColumn("RVOL", format="%.2f"),
            "Price": st.column_config.NumberColumn("Price", format="%.2f"),
            "News catalyst": st.column_config.TextColumn("News catalyst", width="large"),
        }

        def table(d: pd.DataFrame, fall: bool = False) -> pd.DataFrame:
            return pd.DataFrame({
                "Stock": d["ticker"].map(short), "Prob %": ((1 - d["p"]) if fall else d["p"]) * 100, "Signal": d["signal"],
                "RVOL": d["rvol"], "Price": d["price"], "Chg %": d["chg"], "News catalyst": d["catalyst"].str.slice(0, 110),
            })

        st.subheader("Top expected risers")
        show_df(table(df.sort_values("p", ascending=False).head(10)), column_config=cfg)
        st.subheader("Top expected fallers")
        st.caption("Prob % here = probability of a FALL.")
        show_df(table(df.sort_values("p", ascending=True).head(10), fall=True), column_config=cfg)

        st.subheader("Recommended watchlist")
        conv = df[((df["p"] >= thr) | (df["p"] <= 1 - thr)) & (df["rvol"] >= 1.0)]
        if len(conv):
            st.caption("High-conviction signals with volume confirmation (RVOL >= 1.0).")
            t = table(conv.sort_values("p", ascending=False))
            show_df(t, column_config=cfg)
        else:
            st.caption("None qualify yet - closest to the threshold shown instead.")
            near = df.assign(dist=(df["p"] - 0.5).abs()).sort_values("dist", ascending=False).head(5)
            show_df(table(near), column_config=cfg)

    # ---------------- Tab 2 ----------------
    with tab2:
        order = list(df.sort_values("p", ascending=False).index)
        pick = st.selectbox("Stock", order, format_func=lambda t: f"{short(t)} - {name_of(t)}  ({df.loc[t,'p']*100:.0f}%)")
        iv = st.radio("Chart interval", ["Daily", "15-min intraday"], horizontal=True)
        row = df.loc[pick]
        chart_df, intraday = prices[pick], False
        if iv.startswith("15") and not demo:
            idf = load_intraday(pick)
            if idf is not None and len(idf) > 60:
                chart_df, intraday = idf, True
            else:
                st.caption("Intraday data unavailable right now - showing daily.")
        show_fig(candle_fig(chart_df, f"{name_of(pick)} ({short(pick)})", intraday))

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Probability (rise)", f"{row['p']*100:.1f}%")
        m2.metric("Signal", row["signal"].split(" ", 1)[1])
        m3.metric("RSI(14)", f"{row['rsi']:.0f}")
        m4.metric("RVOL", f"{row['rvol']:.2f}x")
        m5, m6, m7, m8 = st.columns(4)
        m5.metric("EMA20 vs EMA50", f"{row['ema_spread']:+.2f}%")
        m6.metric("MACD hist", f"{row['macd_h']:+.3f}%")
        m7.metric("News layer", f"{row['s_news']*100:.0f}%")
        m8.metric("Sector", row["sector"])

        show_fig(attribution_fig(row))
        st.caption(f"Layer probabilities ({layer_src}): technical {row['p_tech']*100:.1f}% - regime {row['p_reg']*100:.1f}% - news {row['s_news']*100:.1f}%. Rule-based indicator scores for reference: technical {row['rule_t']*100:.0f}%, regime {row['rule_r']*100:.0f}%.")

        st.subheader("News sentiment breakdown")
        items = news["stock"].get(pick, [])
        if items:
            now = utcnow()
            nd = pd.DataFrame([{
                "Sentiment": {"Bullish": "🟢 Bullish", "Bearish": "🔴 Bearish", "Neutral": "⚪ Neutral"}[sents[i["title"]]["label"]],
                "Conf": sents[i["title"]]["conf"], "Headline": i["title"], "Source": i["source"],
                "Age (h)": max((now - i["time"]).total_seconds() / 3600, 0),
            } for i in items]).sort_values("Age (h)")
            cnt = nd["Sentiment"].value_counts()
            cc = st.columns(3)
            for col, lab_ in zip(cc, ["🟢 Bullish", "🔴 Bearish", "⚪ Neutral"]):
                col.metric(lab_, int(cnt.get(lab_, 0)))
            show_df(nd, column_config={"Conf": st.column_config.NumberColumn("Conf", format="%.2f"), "Age (h)": st.column_config.NumberColumn("Age (h)", format="%.0f")})
        else:
            st.info("No recent headlines found for this stock - news layer is neutral (50%).")

    # ---------------- Tab 3 ----------------
    with tab3:
        sig_key = (tick_ok, kind, H, T_pct, demo)
        if run_bt:
            with st.spinner("Running walk-forward backtest (first run takes 30-90 s, then cached)..."):
                oos = run_walk_forward(tick_ok, kind, H, T, now_ist().strftime("%Y-%m-%d") + str(demo), prices, bench_df)
            ss["bt"] = {"oos": oos, "key": sig_key}
        bt = ss.get("bt")
        if not bt or bt["oos"].empty:
            st.info("Press **Run Historical Backtest & Show Win-Rate** in the sidebar (open it with the arrow at top-left on a phone).")
        else:
            if bt["key"] != sig_key:
                st.warning("Settings changed since this backtest was run - press the sidebar button to refresh it.")
            oos = bt["oos"]
            sm = summarize_oos(oos)
            a, b, c, d = st.columns(4)
            a.metric("OOS predictions", f"{sm['n_all']:,}")
            b.metric("AUC", f"{sm['auc']:.3f}" if sm["auc"] == sm["auc"] else "n/a")
            c.metric("Brier score", f"{sm['brier']:.3f}" if sm["brier"] == sm["brier"] else "n/a")
            d.metric("Base rate (rise | big move)", f"{sm['base']*100:.1f}%")
            st.caption(f"Out-of-sample range of Technical+Regime probability: {sm['pmin']*100:.0f}% - {sm['pmax']*100:.0f}%.")

            ts = trade_stats(oos, thr, T)
            st.subheader(f"Signals at >= {thr_pct}% / <= {100-thr_pct}%")
            if ts["n"] == 0:
                st.warning(f"No out-of-sample signal reached {thr_pct}% (max was {sm['pmax']*100:.0f}%). Lower the threshold slider to see the win-rate of weaker signals.")
            else:
                e1, e2, e3, e4, e5 = st.columns(5)
                e1.metric("Signals", ts["n"])
                e2.metric(f"Hit-rate (>= {T_pct:g}% move)", f"{ts['strict']*100:.1f}%")
                e3.metric("Win-rate (direction)", f"{ts['win']*100:.1f}%")
                e4.metric("Avg trade (net)", f"{ts['avg']*100:+.2f}%")
                e5.metric("Profit factor", "inf" if ts["pf"] == np.inf else f"{ts['pf']:.2f}")

            sweep = []
            for th in [0.55, 0.58, 0.60, 0.62, 0.65, 0.70, 0.75]:
                s_ = trade_stats(oos, th, T)
                sweep.append({"Threshold %": int(th * 100), "Signals": s_["n"], "Hit-rate %": s_["strict"] * 100, "Win-rate %": s_["win"] * 100, "Avg trade %": s_["avg"] * 100, "Profit factor": s_["pf"]})
            st.subheader("Threshold sweep")
            show_df(pd.DataFrame(sweep), column_config={
                "Hit-rate %": st.column_config.NumberColumn(format="%.1f"), "Win-rate %": st.column_config.NumberColumn(format="%.1f"),
                "Avg trade %": st.column_config.NumberColumn(format="%+.2f"), "Profit factor": st.column_config.NumberColumn(format="%.2f"),
            })
            show_fig(calibration_fig(sm["cal"]))
            st.caption(
                "Method: expanding-window walk-forward with a horizon-length embargo; models are retrained on past data only, then calibrated "
                "(CalibratedClassifierCV, time-ordered folds). Costs of 0.10% per trade deducted. 5-day windows overlap, so signals are not independent. "
                "The news layer cannot be back-tested (no free historical headline archive), so these numbers cover the Technical + Regime layers only. "
                "Short signals are shown for symmetry - in Indian cash markets they mean 'avoid / exit' (shorting needs F&O or intraday)."
            )
            if demo:
                st.warning("This backtest ran on SYNTHETIC data - expect ~50% (a random walk). Run with live data for meaningful results.")

    st.caption("⚠️ Educational and research tool. Not investment advice. Probabilities are model estimates and can be wrong.")


try:
    main()
except Exception as exc:  # last-resort guard so the UI never shows a blank page
    st.error(f"Unexpected error: {exc}")
    st.exception(exc)
