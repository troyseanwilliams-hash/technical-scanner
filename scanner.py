#!/usr/bin/env python3
"""
Daily stock technical scanner.

Fetches daily OHLCV bars from the Yahoo Finance v8 chart API (free, no key,
split-adjusted), computes technical indicators for today and the previous
session, evaluates signals, and publishes JSON to:

    output/latest.json
    output/scans/YYYY-MM-DD.json

Modes:
    python3 scanner.py                # single run, publish immediately
    python3 scanner.py --wait         # retry every 5 min until 16:40 ET for
                                      # today's bars, then publish (stale ok)
    python3 scanner.py --tickers AAPL,ZZZZNOTREAL   # override ticker list

No API keys or secrets are used or emitted.
"""

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import requests

# --------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------

TICKERS = [
    "ANT",   # Anthropic (Nasdaq, IPO Nov 19 2026 - short history)
    "CRWV",
    "QBTS",
    "MRVL",
    "C",
    "CRWD",
    "CEG",
    "LLY",
    "JPM",
    "MOD",   # Modexus Solutions (NYSE)
    "IONQ",
    "MU",
    "NET",   # Cloudflare
    "SPCX",  # SpaceX (IPO Jun 2026 - moderate history)
    "IBM",
    "QUBT",
    "VST",
    "CIBR",  # cybersecurity ETF
    "BUG",   # cybersecurity ETF
    "PANW",
    "DT",
    "SPY",   # market reference
    "QQQ",   # market reference
]

DATA_SOURCE = "Yahoo Finance"
CHART_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{ticker}?range=2y&interval=1d"
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
)
MAX_BARS = 300
FETCH_SLEEP_SEC = 1.0          # avoid Yahoo burst rate-limiting
WAIT_DEADLINE_HOUR = 16        # 16:40 ET
WAIT_DEADLINE_MIN = 40
WAIT_RETRY_SEC = 300

ET = ZoneInfo("America/New_York")
BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "output"
SCANS_DIR = OUTPUT_DIR / "scans"


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------

def r2(x):
    """Round to 2 decimals, preserving None."""
    if x is None:
        return None
    try:
        if pd.isna(x):
            return None
    except (TypeError, ValueError):
        pass
    return round(float(x), 2)


def fetch_bars(ticker):
    """Fetch daily bars for one ticker; returns a DataFrame indexed by date."""
    url = CHART_URL.format(ticker=ticker)
    resp = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=30)
    resp.raise_for_status()
    payload = resp.json()
    chart = payload.get("chart") or {}
    if chart.get("error"):
        raise ValueError(f"Yahoo error: {chart['error']}")
    results = chart.get("result") or []
    if not results:
        raise ValueError("No chart result returned")
    result = results[0]
    timestamps = result.get("timestamp") or []
    quote = (result.get("indicators", {}).get("quote") or [{}])[0]
    if not timestamps or not quote.get("close"):
        raise ValueError("Empty bar series")

    df = pd.DataFrame({
        "open": quote.get("open"),
        "high": quote.get("high"),
        "low": quote.get("low"),
        "close": quote.get("close"),
        "volume": quote.get("volume"),
    })
    df["date"] = [datetime.fromtimestamp(ts, tz=ET).date() for ts in timestamps]
    # Workspace quirk: Yahoo leaves the newest bar's close as None even after
    # the close (the still-forming bar). The final price for that bar is in
    # meta.regularMarketPrice - fill it in for the last bar only.
    if len(df) and pd.isna(df["close"].iloc[-1]):
        rmp = result.get("meta", {}).get("regularMarketPrice")
        if rmp is not None:
            df.loc[df.index[-1], "close"] = float(rmp)
    df = df.dropna(subset=["close"]).reset_index(drop=True)
    if df.empty:
        raise ValueError("No usable bars after cleaning")
    df = df.tail(MAX_BARS).reset_index(drop=True)
    return df


# --------------------------------------------------------------------------
# Indicators
# --------------------------------------------------------------------------

def wilder_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """RSI with Wilder's smoothing. First value at index == period uses the
    simple average of the first `period` gains/losses; subsequent values use
    avg = (prev_avg * (period-1) + current) / period."""
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)

    avg_gain = pd.Series(index=close.index, dtype=float)
    avg_loss = pd.Series(index=close.index, dtype=float)
    rsi = pd.Series(index=close.index, dtype=float)

    if len(close) <= period:
        return rsi  # all NaN -> null

    avg_gain.iloc[period] = gain.iloc[1:period + 1].mean()
    avg_loss.iloc[period] = loss.iloc[1:period + 1].mean()
    for i in range(period + 1, len(close)):
        avg_gain.iloc[i] = (avg_gain.iloc[i - 1] * (period - 1) + gain.iloc[i]) / period
        avg_loss.iloc[i] = (avg_loss.iloc[i - 1] * (period - 1) + loss.iloc[i]) / period

    for i in range(period, len(close)):
        ag, al = avg_gain.iloc[i], avg_loss.iloc[i]
        if al == 0:
            rsi.iloc[i] = 100.0 if ag > 0 else 50.0
        else:
            rs = ag / al
            rsi.iloc[i] = 100.0 - (100.0 / (1.0 + rs))
    return rsi


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    close = df["close"]
    df["sma20"] = close.rolling(20).mean()
    df["sma50"] = close.rolling(50).mean()
    df["sma200"] = close.rolling(200).mean()
    df["rsi14"] = wilder_rsi(close, 14)
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    df["macd"] = ema12 - ema26
    df["macd_signal"] = df["macd"].ewm(span=9, adjust=False).mean()
    df["macd_hist"] = df["macd"] - df["macd_signal"]
    df["vol_avg50"] = df["volume"].rolling(50).mean()
    df["vol_ratio"] = df["volume"] / df["vol_avg50"]
    df["change_pct"] = close.pct_change() * 100.0
    return df


def session_block(row):
    """Build the indicator dict for one session row."""
    vol_avg = None if pd.isna(row["vol_avg50"]) else int(round(float(row["vol_avg50"])))
    return {
        "close": r2(row["close"]),
        "change_pct": r2(row["change_pct"]),
        "volume": int(row["volume"]) if not pd.isna(row["volume"]) else None,
        "vol_avg50": vol_avg,
        "vol_ratio": r2(row["vol_ratio"]),
        "sma20": r2(row["sma20"]),
        "sma50": r2(row["sma50"]),
        "sma200": r2(row["sma200"]),
        "rsi14": r2(row["rsi14"]),
        "macd": r2(row["macd"]),
        "macd_signal": r2(row["macd_signal"]),
        "macd_hist": r2(row["macd_hist"]),
    }


def classic_pivots(bar):
    h, l, c = float(bar["high"]), float(bar["low"]), float(bar["close"])
    p = (h + l + c) / 3.0
    return {
        "P": r2(p),
        "R1": r2(2 * p - l),
        "R2": r2(p + (h - l)),
        "S1": r2(2 * p - h),
        "S2": r2(p - (h - l)),
    }


# --------------------------------------------------------------------------
# Signals
# --------------------------------------------------------------------------

def _f(x):
    return None if x is None or (isinstance(x, float) and pd.isna(x)) else float(x)


def evaluate_signals(df, i_today, swing_high, swing_low, prior_high_52w, prior_low_52w):
    """Signals for session index i_today vs i_today-1. swing_high/swing_low are
    today's reference levels (20 sessions before today)."""
    signals = []
    if i_today < 1:
        return signals
    t = df.iloc[i_today]
    p = df.iloc[i_today - 1]

    close_t, close_p = float(t["close"]), float(p["close"])
    sma50_t, sma50_p = _f(t["sma50"]), _f(p["sma50"])
    sma200_t, sma200_p = _f(t["sma200"]), _f(p["sma200"])
    rsi_t, rsi_p = _f(t["rsi14"]), _f(p["rsi14"])
    macd_t, macd_p = _f(t["macd"]), _f(p["macd"])
    sig_t, sig_p = _f(t["macd_signal"]), _f(p["macd_signal"])
    vr_t = _f(t["vol_ratio"])
    vr_p = _f(p["vol_ratio"])

    def add(type_, direction, detail, invalidation):
        signals.append({
            "type": type_,
            "direction": direction,
            "detail": detail,
            "invalidation": r2(invalidation),
        })

    # --- Moving-average crosses ---
    if None not in (sma50_t, sma50_p, sma200_t, sma200_p):
        if sma50_p <= sma200_p and sma50_t > sma200_t:
            add("golden_cross", "bullish",
                f"SMA50 ({sma50_t:.2f}) crossed above SMA200 ({sma200_t:.2f}); "
                f"previous session SMA50 was {sma50_p:.2f} vs SMA200 {sma200_p:.2f}.",
                sma50_t)
        if sma50_p >= sma200_p and sma50_t < sma200_t:
            add("death_cross", "bearish",
                f"SMA50 ({sma50_t:.2f}) crossed below SMA200 ({sma200_t:.2f}); "
                f"previous session SMA50 was {sma50_p:.2f} vs SMA200 {sma200_p:.2f}.",
                sma50_t)

    if None not in (sma50_t, sma50_p):
        if close_p <= sma50_p and close_t > sma50_t:
            add("close_above_sma50", "bullish",
                f"Close {close_t:.2f} crossed above SMA50 {sma50_t:.2f} "
                f"(previous close {close_p:.2f} vs SMA50 {sma50_p:.2f}).",
                sma50_t)
        if close_p >= sma50_p and close_t < sma50_t:
            add("close_below_sma50", "bearish",
                f"Close {close_t:.2f} crossed below SMA50 {sma50_t:.2f} "
                f"(previous close {close_p:.2f} vs SMA50 {sma50_p:.2f}).",
                sma50_t)

    if None not in (sma200_t, sma200_p):
        if close_p <= sma200_p and close_t > sma200_t:
            add("close_above_sma200", "bullish",
                f"Close {close_t:.2f} crossed above SMA200 {sma200_t:.2f} "
                f"(previous close {close_p:.2f} vs SMA200 {sma200_p:.2f}).",
                sma200_t)
        if close_p >= sma200_p and close_t < sma200_t:
            add("close_below_sma200", "bearish",
                f"Close {close_t:.2f} crossed below SMA200 {sma200_t:.2f} "
                f"(previous close {close_p:.2f} vs SMA200 {sma200_p:.2f}).",
                sma200_t)

    # --- Breakout / breakdown (today, vs today's swing levels) ---
    breakout_today = (
        swing_high is not None and vr_t is not None
        and close_t > swing_high and vr_t >= 1.5
    )
    if breakout_today:
        add("breakout", "bullish",
            f"Close {close_t:.2f} broke above the 20-session swing high "
            f"{swing_high:.2f} on volume ratio {vr_t:.2f} (volume "
            f"{int(t['volume']):,} vs 50-day avg "
            f"{int(round(float(t['vol_avg50']))):,}).",
            swing_high)
    if swing_low is not None and vr_t is not None and close_t < swing_low and vr_t >= 1.5:
        add("breakdown", "bearish",
            f"Close {close_t:.2f} broke below the 20-session swing low "
            f"{swing_low:.2f} on volume ratio {vr_t:.2f} (volume "
            f"{int(t['volume']):,} vs 50-day avg "
            f"{int(round(float(t['vol_avg50']))):,}).",
            swing_low)

    # --- Failed breakout: yesterday broke out, today closed back below
    #     that same swing high level. ---
    if i_today >= 2 and i_today - 1 >= 20:
        y = df.iloc[i_today - 1]
        window_y = df.iloc[i_today - 21:i_today - 1]
        swing_high_y = float(window_y["high"].max())
        if (vr_p is not None and float(y["close"]) > swing_high_y and vr_p >= 1.5
                and close_t < swing_high_y):
            add("failed_breakout", "bearish",
                f"Previous session closed {float(y['close']):.2f} above the swing "
                f"high {swing_high_y:.2f} on volume ratio {vr_p:.2f}, but today "
                f"closed back below it at {close_t:.2f}.",
                swing_high_y)

    # --- New 52-week high / low (vs the prior 252 sessions) ---
    if prior_high_52w is not None and float(t["high"]) >= prior_high_52w:
        add("new_52w_high", "bullish",
            f"Today's high {float(t['high']):.2f} met or exceeded the prior "
            f"52-week high {prior_high_52w:.2f}.",
            prior_high_52w)
    if prior_low_52w is not None and float(t["low"]) <= prior_low_52w:
        add("new_52w_low", "bearish",
            f"Today's low {float(t['low']):.2f} met or fell below the prior "
            f"52-week low {prior_low_52w:.2f}.",
            prior_low_52w)

    # --- RSI crosses ---
    if None not in (rsi_t, rsi_p):
        if rsi_p < 30 <= rsi_t:
            add("rsi_up_from_oversold", "bullish",
                f"RSI14 rose from {rsi_p:.2f} (oversold, below 30) to {rsi_t:.2f}, "
                f"crossing back above the 30 line.",
                close_t)
        if rsi_p > 70 >= rsi_t:
            add("rsi_down_from_overbought", "bearish",
                f"RSI14 fell from {rsi_p:.2f} (overbought, above 70) to {rsi_t:.2f}, "
                f"crossing back below the 70 line.",
                close_t)

    # --- MACD crosses ---
    if None not in (macd_t, macd_p, sig_t, sig_p):
        if macd_p <= sig_p and macd_t > sig_t:
            add("macd_bull_cross", "bullish",
                f"MACD {macd_t:.2f} crossed above its signal line {sig_t:.2f} "
                f"(previous session MACD {macd_p:.2f} vs signal {sig_p:.2f}).",
                close_t)
        if macd_p >= sig_p and macd_t < sig_t:
            add("macd_bear_cross", "bearish",
                f"MACD {macd_t:.2f} crossed below its signal line {sig_t:.2f} "
                f"(previous session MACD {macd_p:.2f} vs signal {sig_p:.2f}).",
                close_t)

    return signals


# --------------------------------------------------------------------------
# Per-ticker processing
# --------------------------------------------------------------------------

def process_ticker(ticker, today_et):
    entry = {
        "ticker": ticker,
        "status": "error",
        "error": None,
        "bar_date": None,
        "today": None,
        "previous": None,
        "high_52w": None,
        "low_52w": None,
        "swing_high_20": None,
        "swing_low_20": None,
        "pivots": None,
        "signals": [],
    }
    try:
        df = fetch_bars(ticker)
        df = add_indicators(df)
        i = len(df) - 1
        last = df.iloc[i]
        bar_date = last["date"]
        entry["bar_date"] = bar_date.isoformat()
        entry["status"] = "ok" if bar_date == today_et else "stale"
        entry["today"] = session_block(last)
        if i >= 1:
            entry["previous"] = session_block(df.iloc[i - 1])
            entry["pivots"] = classic_pivots(df.iloc[i - 1])

        # 52-week range: last 252 sessions including today (or all available).
        window52 = df.iloc[max(0, i - 251):i + 1]
        entry["high_52w"] = r2(window52["high"].max())
        entry["low_52w"] = r2(window52["low"].min())
        prior52 = df.iloc[max(0, i - 252):i]
        prior_high_52w = float(prior52["high"].max()) if len(prior52) else None
        prior_low_52w = float(prior52["low"].min()) if len(prior52) else None

        # Swing levels: 20 sessions strictly before today.
        swing_high = swing_low = None
        if i >= 20:
            window20 = df.iloc[i - 20:i]
            swing_high = float(window20["high"].max())
            swing_low = float(window20["low"].min())
            entry["swing_high_20"] = r2(swing_high)
            entry["swing_low_20"] = r2(swing_low)

        entry["signals"] = evaluate_signals(
            df, i, swing_high, swing_low, prior_high_52w, prior_low_52w)
    except Exception as exc:  # one bad ticker must never stop the others
        entry["status"] = "error"
        entry["error"] = f"{type(exc).__name__}: {exc}"
    return entry


def run_scan(tickers):
    today_et = datetime.now(ET).date()
    entries = []
    for idx, ticker in enumerate(tickers):
        if idx > 0:
            time.sleep(FETCH_SLEEP_SEC)
        entries.append(process_ticker(ticker, today_et))
    return entries


def publish(entries):
    dated = [e["bar_date"] for e in entries if e.get("bar_date")]
    as_of = max(dated) if dated else datetime.now(ET).date().isoformat()
    doc = {
        "as_of": as_of,
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "data_source": DATA_SOURCE,
        "tickers": entries,
    }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    SCANS_DIR.mkdir(parents=True, exist_ok=True)
    text = json.dumps(doc, indent=2)
    (OUTPUT_DIR / "latest.json").write_text(text + "\n")
    (SCANS_DIR / f"{as_of}.json").write_text(text + "\n")
    return doc


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def main(argv=None):
    parser = argparse.ArgumentParser(description="Daily stock technical scanner")
    parser.add_argument("--wait", action="store_true",
                        help="Retry every 5 min until 16:40 ET for today's bars")
    parser.add_argument("--tickers", type=str, default=None,
                        help="Comma-separated override for the ticker list")
    args = parser.parse_args(argv)

    tickers = ([t.strip().upper() for t in args.tickers.split(",") if t.strip()]
               if args.tickers else list(TICKERS))

    if args.wait:
        now_et = datetime.now(ET)
        if now_et.weekday() >= 5:
            print("Weekend (ET) - skipping run, nothing published.")
            return 0
        deadline = now_et.replace(hour=WAIT_DEADLINE_HOUR,
                                  minute=WAIT_DEADLINE_MIN, second=0, microsecond=0)
        while True:
            entries = run_scan(tickers)
            today_str = datetime.now(ET).date().isoformat()
            pending = [e["ticker"] for e in entries
                       if e["status"] == "stale" and e["bar_date"] != today_str]
            # 'stale' entries whose bar_date is today cannot happen; any stale
            # entry means today's final bar is not out yet for that ticker.
            stale = [e["ticker"] for e in entries if e["status"] == "stale"]
            if not stale or datetime.now(ET) >= deadline:
                doc = publish(entries)
                print(f"Published as_of={doc['as_of']} "
                      f"generated_at={doc['generated_at']} "
                      f"(stale: {stale if stale else 'none'})")
                return 0
            print(f"{datetime.now(ET).strftime('%H:%M:%S')} ET - waiting on "
                  f"today's bars for: {', '.join(stale)}; retrying in 5 min.")
            time.sleep(WAIT_RETRY_SEC)
    else:
        entries = run_scan(tickers)
        doc = publish(entries)
        ok = sum(1 for e in entries if e["status"] == "ok")
        stale = sum(1 for e in entries if e["status"] == "stale")
        err = sum(1 for e in entries if e["status"] == "error")
        print(f"Published as_of={doc['as_of']} generated_at={doc['generated_at']} "
              f"| ok={ok} stale={stale} error={err} of {len(entries)} tickers")
        for e in entries:
            if e["status"] == "error":
                print(f"  ERROR {e['ticker']}: {e['error']}")
        return 0


if __name__ == "__main__":
    sys.exit(main())
