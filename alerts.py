#!/usr/bin/env python3
"""
NSE alert bot: warns when a Nifty 50 stock has a good chance of touching +2% within the next 2 trading days.

Sends the stock name, price, estimated target and the time window to Telegram (free) and/or SMS (Twilio).
Runs on a schedule via GitHub Actions (see .github/workflows/alerts.yml). Educational only - not investment advice.

Local test (no internet / no keys needed):
    python alerts.py --demo --dry-run --force --min-prob 0.2
Secrets are read from environment variables only (never put them in the code):
    TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID
    TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN, TWILIO_FROM, ALERT_PHONE   (phone like +91XXXXXXXXXX)
"""
from __future__ import annotations

import argparse
import html
import json
import os
import re
import sys
import warnings
import zlib
from datetime import datetime, timedelta, timezone
from urllib.parse import quote_plus
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

warnings.filterwarnings("ignore")

IST = ZoneInfo("Asia/Kolkata")
BENCH = "^NSEI"
H = 2            # look-ahead: next 2 trading sessions
TARGET = 0.02    # +2 % touch (intraday high counts)

NAMES = {
    "ADANIENT": "Adani Enterprises", "ADANIPORTS": "Adani Ports", "APOLLOHOSP": "Apollo Hospitals",
    "ASIANPAINT": "Asian Paints", "AXISBANK": "Axis Bank", "BAJAJ-AUTO": "Bajaj Auto", "BAJFINANCE": "Bajaj Finance",
    "BAJAJFINSV": "Bajaj Finserv", "BEL": "Bharat Electronics", "BHARTIARTL": "Bharti Airtel", "CIPLA": "Cipla",
    "COALINDIA": "Coal India", "DRREDDY": "Dr Reddys", "EICHERMOT": "Eicher Motors", "ETERNAL": "Eternal Zomato",
    "GRASIM": "Grasim", "HCLTECH": "HCL Technologies", "HDFCBANK": "HDFC Bank", "HDFCLIFE": "HDFC Life",
    "HINDALCO": "Hindalco", "HINDUNILVR": "Hindustan Unilever", "ICICIBANK": "ICICI Bank", "INDIGO": "IndiGo",
    "INFY": "Infosys", "ITC": "ITC", "JIOFIN": "Jio Financial", "JSWSTEEL": "JSW Steel", "KOTAKBANK": "Kotak Bank",
    "LT": "Larsen & Toubro", "M&M": "Mahindra & Mahindra", "MARUTI": "Maruti Suzuki", "MAXHEALTH": "Max Healthcare",
    "NESTLEIND": "Nestle India", "NTPC": "NTPC", "ONGC": "ONGC", "POWERGRID": "Power Grid", "RELIANCE": "Reliance",
    "SBILIFE": "SBI Life", "SBIN": "State Bank of India", "SHRIRAMFIN": "Shriram Finance", "SUNPHARMA": "Sun Pharma",
    "TATACONSUM": "Tata Consumer", "TATASTEEL": "Tata Steel", "TCS": "TCS", "TECHM": "Tech Mahindra", "TITAN": "Titan",
    "TMPV": "Tata Motors PV", "TRENT": "Trent", "ULTRACEMCO": "UltraTech Cement", "WIPRO": "Wipro",
}
TICKERS = [s + ".NS" for s in NAMES]

FEATS = ["rsi", "ema_spread", "px_vs_ema20", "macd_h", "rvol", "ret1", "ret5", "ret20", "atr_pct",
         "hl_pct", "close_loc", "dist_hi20", "b_spread", "b_ret20", "b_px", "rel20"]


def short(t: str) -> str:
    return t.replace(".NS", "")


def log(*a):
    print(*a, flush=True)


# ------------------------------------------------------------------ data
def _clean(df):
    cols = ["Open", "High", "Low", "Close", "Volume"]
    if df is None or len(df) == 0 or not all(c in df.columns for c in cols):
        return None
    df = df[cols].dropna(subset=["Close"]).copy()
    for c in ["Open", "High", "Low"]:
        df[c] = df[c].fillna(df["Close"])
    df["Volume"] = df["Volume"].fillna(0)
    idx = pd.to_datetime(df.index)
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_localize(None)
    df.index = idx.normalize()
    df = df[~df.index.duplicated(keep="last")].sort_index()
    return df if len(df) >= 150 else None


def load_prices():
    import yfinance as yf

    raw = None
    for _ in range(2):
        try:
            raw = yf.download(TICKERS + [BENCH], period="5y", interval="1d", auto_adjust=True,
                              group_by="ticker", threads=True, progress=False)
            if raw is not None and len(raw):
                break
        except Exception as e:  # network hiccup - retry once
            log("download error:", e)
    data = {}
    if raw is not None and len(raw):
        for t in TICKERS + [BENCH]:
            try:
                d = _clean(raw[t])
            except Exception:
                d = None
            if d is not None:
                data[t] = d
    return data


def synth_prices(n=1300):
    end = pd.Timestamp.now(tz=IST).tz_localize(None).normalize()
    idx = pd.bdate_range(end=end, periods=n)
    rng = np.random.default_rng(11)
    drift = np.repeat(rng.choice([0.0007, -0.0004, 0.0002], size=n // 100 + 1), 100)[:n]
    mkt = drift + rng.normal(0, 0.008, n)
    out = {}
    for t in TICKERS + [BENCH]:
        r = np.random.default_rng(zlib.crc32(t.encode()))
        if t == BENCH:
            ret, base = mkt, 24000.0
        else:
            ret, base = r.uniform(0.7, 1.3) * mkt + r.normal(0, r.uniform(0.008, 0.017), n), r.uniform(150, 4000)
        cum = np.cumsum(ret)
        close = base * np.exp(cum - cum[-1])
        op = np.r_[close[0], close[:-1]] * (1 + r.normal(0, 0.003, n))
        hi = np.maximum(op, close) * (1 + np.abs(r.normal(0, 0.006, n)))
        lo = np.minimum(op, close) * (1 - np.abs(r.normal(0, 0.006, n)))
        vol = (0.0 if t == BENCH else r.uniform(5e5, 8e6)) * np.exp(r.normal(0, 0.35, n)) * (1 + 25 * np.abs(ret))
        out[t] = pd.DataFrame({"Open": op, "High": hi, "Low": lo, "Close": close, "Volume": vol}, index=idx)
    return out


# ------------------------------------------------------------------ features / model
def ema(s, span):
    return s.ewm(span=span, adjust=False, min_periods=span).mean()


def feats(df):
    c, h, l, v = df["Close"], df["High"], df["Low"], df["Volume"]
    f = pd.DataFrame(index=df.index)
    f["close"], f["high"] = c, h
    d = c.diff()
    ru = d.clip(lower=0).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    rd = (-d.clip(upper=0)).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    f["rsi"] = 100 - 100 / (1 + ru / (rd + 1e-12))
    e20, e50 = ema(c, 20), ema(c, 50)
    f["ema20"], f["ema50"] = e20, e50
    f["ema_spread"], f["px_vs_ema20"] = (e20 - e50) / e50, c / e20 - 1
    macd = ema(c, 12) - ema(c, 26)
    f["macd_h"] = (macd - macd.ewm(span=9, adjust=False, min_periods=9).mean()) / c
    avgv = v.rolling(20).mean().shift(1)
    f["rvol"] = (v / avgv.replace(0, np.nan)).replace([np.inf, -np.inf], np.nan).fillna(1.0).clip(0, 6)
    f["ret1"], f["ret5"], f["ret20"] = c.pct_change(), c.pct_change(5), c.pct_change(20)
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    f["atr_pct"] = tr.rolling(14).mean() / c
    f["hl_pct"] = (h - l) / c
    f["close_loc"] = ((c - l) / (h - l).replace(0, np.nan)).fillna(0.5)
    f["dist_hi20"] = c / h.rolling(20).max() - 1
    return f


def build_panel(prices):
    bf = feats(prices[BENCH])
    bench = pd.DataFrame({"b_spread": bf["ema_spread"], "b_ret20": bf["ret20"], "b_px": bf["px_vs_ema20"]})
    rows = []
    for t, df in prices.items():
        if t == BENCH:
            continue
        f = feats(df).join(bench.reindex(df.index).ffill())
        f["rel20"] = f["ret20"] - f["b_ret20"]
        hi = pd.concat([df["High"].shift(-k) for k in range(1, H + 1)], axis=1).max(axis=1)
        f["fwd_max"] = hi / df["Close"] - 1
        f["y"] = np.where(f["fwd_max"].notna(), (f["fwd_max"] >= TARGET).astype(float), np.nan)
        f["ticker"] = t
        rows.append(f)
    panel = pd.concat(rows)
    panel.index.name = "date"
    return panel, bf


def fit_model(X, y):
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import TimeSeriesSplit
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    base = make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=500))
    return CalibratedClassifierCV(base, method="sigmoid", cv=TimeSeriesSplit(n_splits=3)).fit(X, y)


def _holdout(lab):
    """Train on the first 80 % of dates, predict the last 20 %. Returns (y_true, p) or None."""
    dates = np.sort(lab.index.unique())
    k = int(len(dates) * 0.8)
    tr = lab[lab.index <= dates[max(k - H - 1, 0)]].sort_index()
    te = lab[lab.index > dates[k]]
    if len(tr) < 1000 or len(te) < 200 or tr["y"].nunique() < 2:
        return None
    m = fit_model(tr[FEATS].values, tr["y"].values)
    return te["y"].values, m.predict_proba(te[FEATS].values)[:, 1]


def holdout_stats(lab, thr):
    """How often did p>=thr really reach +2 % within 2 days on data the model had not seen?"""
    r = _holdout(lab)
    if r is None:
        return None
    y, p = r
    sel = p >= thr
    return {"base": float(y.mean()), "n": int(sel.sum()), "hit": float(y[sel].mean()) if sel.any() else float("nan")}


def log_holdout_table(lab):
    r = _holdout(lab)
    if r is None:
        log("Holdout: not enough data")
        return
    y, p = r
    log(f"HOLDOUT (last 20% of history, unseen): rows={len(y)} base rate of +2% in 2 days = {y.mean():.1%}")
    for th in (0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55):
        sel = p >= th
        log(f"  p>={th:.0%}: signals={int(sel.sum()):6d}  hit-rate={y[sel].mean():.1%}" if sel.any() else f"  p>={th:.0%}: no signals")
    top = p >= np.quantile(p, 0.95)
    log(f"  top 5% of predictions: hit-rate={y[top].mean():.1%} (n={int(top.sum())})")


# ------------------------------------------------------------------ news
LEX = {
    "beat": 1.0, "surge": 1.2, "jump": 1.0, "rall": 1.0, "gain": 0.8, "upgrade": 1.2, "outperform": 1.0, "record": 0.8,
    "strong": 0.8, "robust": 0.9, "profit": 0.6, "growth": 0.6, "rise": 0.6, "soar": 1.2, "buy": 0.7, "bullish": 1.2,
    "boost": 0.8, "expansion": 0.7, "win": 0.7, "upbeat": 1.0, "positive": 0.7, "rebound": 0.8, "inflow": 0.6,
    "miss": -1.0, "plunge": -1.3, "slump": -1.2, "slide": -1.0, "fall": -0.8, "drop": -0.8, "downgrade": -1.2,
    "weak": -0.9, "loss": -0.9, "probe": -1.0, "fraud": -1.5, "penalt": -0.9, "decline": -0.8, "cut": -0.6,
    "selloff": -1.2, "bearish": -1.2, "concern": -0.7, "warning": -0.9, "default": -1.3, "resign": -0.8,
    "lawsuit": -0.9, "slowdown": -0.9, "crash": -1.4, "tumble": -1.2, "tank": -1.1, "headwind": -0.8, "ban": -0.8,
}
NEG = {"not", "no", "never", "without", "fails", "fail"}


def lex(text):
    toks = re.findall(r"[a-z\-']+", text.lower())
    s = 0.0
    for i, tk in enumerate(toks):
        for stem, val in LEX.items():
            if tk.startswith(stem):
                s += -0.8 * val if any(x in NEG for x in toks[max(0, i - 2):i]) else val
                break
    return float(np.clip(s / 2, -1, 1))


def news_for(name, demo=False):
    """Return (net_sentiment[-1,1], top headline). Recency-weighted. Never raises."""
    if demo:
        return 0.2, f"{name} brokerages raise target price (demo headline)"
    try:
        import feedparser

        url = f"https://news.google.com/rss/search?q={quote_plus(name + ' NSE stock when:3d')}&hl=en-IN&gl=IN&ceid=IN:en"
        r = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=8)
        feed = feedparser.parse(r.content)
        items, now = [], datetime.now(timezone.utc).replace(tzinfo=None)
        for e in feed.entries[:10]:
            title = html.unescape(re.sub(r"\s+-\s+[^-]+$", "", e.get("title", ""))).strip()
            try:
                age = (now - datetime(*e.published_parsed[:6])).total_seconds() / 3600
            except Exception:
                age = 24
            items.append((title, lex(title), 0.5 ** (max(age, 0) / 36)))
        if not items:
            return 0.0, ""
        w = np.array([i[2] for i in items])
        net = float((w * np.array([i[1] for i in items])).sum() / w.sum())
        top = max(items, key=lambda i: abs(i[1]) * i[2])[0]
        return net, top
    except Exception:
        return 0.0, ""


# ------------------------------------------------------------------ sending
def send_telegram(text):
    tok, chat = os.getenv("TELEGRAM_BOT_TOKEN"), os.getenv("TELEGRAM_CHAT_ID")
    if not (tok and chat):
        return None
    r = requests.post(f"https://api.telegram.org/bot{tok}/sendMessage",
                      json={"chat_id": chat, "text": text, "disable_web_page_preview": True}, timeout=20)
    r.raise_for_status()
    return True


def send_sms(text):
    sid, tok = os.getenv("TWILIO_ACCOUNT_SID"), os.getenv("TWILIO_AUTH_TOKEN")
    frm, to = os.getenv("TWILIO_FROM"), os.getenv("ALERT_PHONE")
    if not (sid and tok and frm and to):
        return None
    r = requests.post(f"https://api.twilio.com/2010-04-01/Accounts/{sid}/Messages.json",
                      data={"From": frm, "To": to, "Body": text[:600]}, auth=(sid, tok), timeout=20)
    r.raise_for_status()
    return True


# ------------------------------------------------------------------ main
def next_sessions(now: datetime, n: int):
    d, out = now.date(), []
    while len(out) < n:
        d += timedelta(days=1)
        if d.weekday() < 5:
            out.append(d)
    return out


def market_session(now):
    return now.weekday() < 5 and now.replace(hour=9, minute=20, second=0) <= now <= now.replace(hour=16, minute=15, second=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--dry-run", action="store_true", default=os.getenv("ALERT_DRY_RUN") == "true")
    ap.add_argument("--force", action="store_true", default=os.getenv("ALERT_FORCE") == "true")
    ap.add_argument("--min-prob", type=float, default=float(os.getenv("ALERT_PROB_MIN", "0.40")))
    ap.add_argument("--max-alerts", type=int, default=int(os.getenv("ALERT_MAX_PER_RUN", "5")))
    ap.add_argument("--state", default=os.getenv("ALERT_STATE", "sent.json"))
    a = ap.parse_args()

    now = datetime.now(IST)
    if not (a.force or a.demo or market_session(now)):
        log(f"{now:%a %H:%M} IST - outside NSE hours, nothing to do.")
        return 0

    prices = synth_prices() if a.demo else load_prices()
    if BENCH not in prices or len([t for t in prices if t != BENCH]) < 10:
        log("Not enough price data (Yahoo unreachable?). Exiting without alerts.")
        return 0
    last_bar = prices[BENCH].index[-1].date()
    if not (a.force or a.demo) and last_bar != now.date():
        log(f"Latest bar is {last_bar}, not today - market holiday or data lag. Skipping.")
        return 0

    panel, bf = build_panel(prices)
    lab = panel.dropna(subset=FEATS)
    train = lab[lab["y"].notna()].sort_index()
    model = fit_model(train[FEATS].values, train["y"].values)
    hs = holdout_stats(train, a.min_prob)
    log_holdout_table(train)

    last = lab.groupby("ticker").tail(1).reset_index().set_index("ticker")
    last["p"] = model.predict_proba(last[FEATS].values)[:, 1]

    # session-aware RVOL: scale today's partial volume to a full-session equivalent
    cutoff = now.replace(hour=15, minute=30, second=0)
    if market_session(now) and not a.demo and now <= cutoff:
        frac = float(np.clip((now - now.replace(hour=9, minute=15, second=0)).total_seconds() / 60 / 375, 0.15, 1.0))
        m = last["date"] == pd.Timestamp(now.date())
        last.loc[m, "rvol"] = (last.loc[m, "rvol"] / frac).clip(0, 6)

    bl = bf.dropna(subset=["ema50"]).iloc[-1]
    down = bool(bl["close"] < bl["ema50"] and bl["ema20"] < bl["ema50"])
    thr = a.min_prob + (0.05 if down else 0.0)
    log(f"Scanned {len(last)} stocks | benchmark {'DOWNTREND' if down else 'ok'} | threshold {thr:.0%} | max p {last['p'].max():.0%}")

    # state: avoid repeat alerts for the same stock within 3 days
    state = {}
    if os.path.exists(a.state):
        try:
            state = json.load(open(a.state))
        except Exception:
            state = {}
    state = {k: v for k, v in state.items() if (now.date() - datetime.fromisoformat(v).date()).days < 10}

    cands = last[(last["p"] >= thr)].sort_values("p", ascending=False)
    alerts = []
    for t, r in cands.iterrows():
        if t in state and (now.date() - datetime.fromisoformat(state[t]).date()).days < 3:
            continue
        if not (40 <= r["rsi"] <= 78 and r["px_vs_ema20"] > -0.01 and r["rvol"] >= 1.0):
            continue
        net, headline = news_for(NAMES.get(short(t), short(t)), a.demo)
        if net < -0.15:
            continue
        hist = panel[(panel["ticker"] == t) & (panel["fwd_max"] >= TARGET)].tail(250)["fwd_max"]
        typical = float(np.clip(hist.median(), TARGET, 0.06)) if len(hist) >= 5 else 0.025
        alerts.append({"t": t, "price": float(r["close"]), "p": float(r["p"]), "typ": typical, "rvol": float(r["rvol"]),
                       "net": net, "head": headline, "trigger": float(r["high"])})
        if len(alerts) >= a.max_alerts:
            break

    log(f"{len(cands)} above threshold, {len(alerts)} passed trend/volume/news filters.")
    if not alerts:
        return 0

    sess = next_sessions(now, H)
    deadline = sess[-1].strftime("%a %d %b")
    stamp = now.strftime("%d %b %H:%M IST")
    full, shortm = [f"NSE ALERT {stamp}"], [f"NSE ALERT {stamp}"]
    for x in alerts:
        tgt = x["price"] * (1 + x["typ"])
        name = NAMES.get(short(x["t"]), short(x["t"]))
        full.append(
            f"\n{name} ({short(x['t'])})  Rs {x['price']:,.2f}\n"
            f"Chance of +2% within 2 sessions: {x['p']:.0%} (RVOL {x['rvol']:.1f}x)\n"
            f"Estimated target: Rs {tgt:,.2f} (+{x['typ']*100:.1f}% typical; minimum +2% = Rs {x['price']*1.02:,.2f})\n"
            f"When: any time up to close of {deadline}. Exact time cannot be predicted; momentum confirms if price holds above Rs {x['trigger']:,.2f}"
            + (f"\nNews: {x['head'][:110]}" if x["head"] else "")
        )
        shortm.append(f"{short(x['t'])} Rs{x['price']:,.0f} P(+2%/2d)={x['p']:.0%} tgt Rs{tgt:,.0f} (+{x['typ']*100:.1f}%) by {deadline}")
    foot = "\nModel check: "
    foot += (f"when p>={thr:.0%}, +2% was reached within 2 days {hs['hit']:.0%} of the time (n={hs['n']}, base rate {hs['base']:.0%})."
             if hs and hs["n"] else "no historical sample at this threshold.")
    full.append(foot + "\nNot investment advice.")
    shortm.append("Not advice")
    msg_full, msg_short = "\n".join(full), "\n".join(shortm)

    if a.dry_run or a.demo:
        log("---- DRY RUN: Telegram message ----\n" + msg_full + "\n---- SMS version ----\n" + msg_short)
        return 0

    sent = []
    for name, fn, text in (("telegram", send_telegram, msg_full), ("sms", send_sms, msg_short)):
        try:
            if fn(text):
                sent.append(name)
        except Exception as e:  # never print secrets
            log(f"{name} send failed: {type(e).__name__}: {str(e)[:120]}")
    if not sent:
        log("NO CHANNEL SENT - add TELEGRAM_* and/or TWILIO_*/ALERT_PHONE secrets. Message was:\n" + msg_full)
        return 0
    for x in alerts:
        state[x["t"]] = now.isoformat()
    json.dump(state, open(a.state, "w"))
    log("Sent via:", ", ".join(sent))
    return 0


if __name__ == "__main__":
    sys.exit(main())
