# technical-scanner

Daily technical indicator scan for a fixed ticker list, computed after every US market close from Yahoo Finance daily bars (split-adjusted, most recent 300 sessions).

**Latest results:** [`output/latest.json`](output/latest.json) — overwritten each run.
**Raw URL (stable):** https://raw.githubusercontent.com/troyseanwilliams-hash/technical-scanner/main/output/latest.json
**Dated history:** `output/scans/YYYY-MM-DD.json`

Tickers: ANT, CRWV, QBTS, MRVL, C, CRWD, CEG, LLY, JPM, MOD, IONQ, MU, NET, SPCX, plus SPY and QQQ as market references. The list lives in one `TICKERS` array at the top of `scanner.py`.

Per ticker, per run: close, change %, volume and 50-day volume ratio, SMA 20/50/200, Wilder RSI(14), MACD (12/26/9), 52-week high/low, prior-20-session swing high/low, and classic pivot levels (P, R1, R2, S1, S2) from the prior session — computed for today and the previous session, plus every signal that fires (crosses, breakouts/breakdowns, new 52-week extremes, RSI and MACD crosses, failed breakouts), each with a plain-English detail line and an invalidation level.

Runs weekdays ~4:20 PM ET; if the final bar is not yet available the scanner retries every 5 minutes until 4:40 PM ET, then publishes with the affected tickers marked `stale`. A ticker that fails is recorded with status `error` and never blocks the others. Indicators that need more history than a ticker has (e.g. ANT's SMA200) are `null`, never estimated.
