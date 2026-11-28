#!/usr/bin/env python3
"""
EMA9 / VWAP options agent  (PAPER TRADING ONLY - no broker connection)
=====================================================================
Runs every ~5 minutes in the cloud (GitHub Actions) during US market hours.

Signal (per ticker, on completed 5-minute bars, regular session only):
  EMA9 crosses ABOVE session VWAP  ->  BUY CALLS
  EMA9 crosses BELOW session VWAP  ->  BUY PUTS
  Buying only. Never sells/writes options.

Sizing: $2,500 per trade -> contracts = floor(2500 / (ask * 100)).
Fills are simulated at the ASK when buying and the BID when selling.

Exits (first one hit):
  - premium stop   : bid <= entry * (1 - STOP_PCT)
  - premium target : bid >= entry * (1 + TARGET_PCT)
  - opposite cross : close, then open the opposite side
  - time           : everything flat by 15:45 ET, no new entries after 15:30 ET

State (open positions, trade log) is saved in state/ and committed back to the repo.
Alerts go to Telegram if TELEGRAM_TOKEN and TELEGRAM_CHAT_ID are set.
"""
import json
import math
import os
import sys
import time
from datetime import datetime, date, timedelta, time as dtime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

# ─────────────────────────── CONFIG ───────────────────────────
TICKERS = {
    # ticker : option selection rules
    "SPY":  {"min_dte": 0, "target_delta": 0.30},   # SPY has daily expiries -> 0DTE allowed
    "MU":   {"min_dte": 1, "target_delta": 0.40},
    "TSLA": {"min_dte": 1, "target_delta": 0.40},
    "SPCX": {"min_dte": 1, "target_delta": 0.40},   # SpaceX
}
DOLLARS_PER_TRADE = 2500
STOP_PCT = 0.30            # exit if option loses 30% of premium
TARGET_PCT = 0.60          # exit if option gains 60%
SKIP_OPEN_MIN = 15         # ignore crosses in the first 15 minutes
LAST_ENTRY = dtime(15, 30)
FLAT_BY = dtime(15, 45)
MAX_TRADES_PER_TICKER_PER_DAY = 4   # stops it churning in choppy, sideways markets
DAILY_LOSS_LIMIT = 2500    # agent stops opening new trades for the day after this loss
BAR_MIN = 5
MAX_SPREAD_PCT = 0.15      # skip contracts whose bid/ask spread is > 15% of mid
MIN_OPEN_INTEREST = 50
RISK_FREE = 0.04

NY = ZoneInfo("America/New_York")
STATE_DIR = Path(os.environ.get("STATE_DIR", Path(__file__).parent / "state"))
POS_FILE = STATE_DIR / "positions.json"
TRADES_FILE = STATE_DIR / "trades.csv"
META_FILE = STATE_DIR / "meta.json"


# ─────────────────────────── helpers ───────────────────────────
def log(msg):
    print(f"[{datetime.now(NY):%Y-%m-%d %H:%M:%S} ET] {msg}", flush=True)


def notify(msg):
    log("ALERT: " + msg.replace("\n", " | "))
    import requests
    # WhatsApp via CallMeBot (free, personal use)
    phone, key = os.environ.get("WHATSAPP_PHONE"), os.environ.get("CALLMEBOT_APIKEY")
    if phone and key:
        try:
            r = requests.get("https://api.callmebot.com/whatsapp.php",
                             params={"phone": phone, "text": msg, "apikey": key}, timeout=20)
            import re as _re
            body = _re.sub(r"<[^>]+>", " ", r.text)
            body = " ".join(body.split())[:300]
            log(f"whatsapp: HTTP {r.status_code} | {body}")
            time.sleep(2)  # CallMeBot rate-limits rapid messages
        except Exception as e:
            log(f"whatsapp failed: {e}")
    # optional Telegram
    tok, chat = os.environ.get("TELEGRAM_TOKEN"), os.environ.get("TELEGRAM_CHAT_ID")
    if tok and chat:
        try:
            requests.post(f"https://api.telegram.org/bot{tok}/sendMessage",
                          data={"chat_id": chat, "text": msg}, timeout=10)
        except Exception as e:
            log(f"telegram failed: {e}")


def load_json(path, default):
    try:
        return json.loads(path.read_text())
    except Exception:
        return default


def save_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str))


def append_trade(row):
    TRADES_FILE.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame([row])
    df.to_csv(TRADES_FILE, mode="a", header=not TRADES_FILE.exists(), index=False)


# ─────────────────────────── market data (swappable) ───────────────────────────
class YahooData:
    """Free data. Quotes are ~15 min delayed for options - fine for paper testing."""

    def __init__(self):
        import yfinance as yf
        self.yf = yf

    def _retry(self, fn, tries=3):
        for i in range(tries):
            try:
                return fn()
            except Exception as e:
                if i == tries - 1:
                    raise
                log(f"retry after error: {e}")
                time.sleep(3 * (i + 1))

    def bars(self, ticker):
        def f():
            df = self.yf.download(ticker, period="5d", interval=f"{BAR_MIN}m",
                                  progress=False, auto_adjust=False, prepost=False)
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            df = df.rename(columns=str.lower)[["open", "high", "low", "close", "volume"]]
            idx = df.index.tz_localize("UTC") if df.index.tz is None else df.index
            df.index = idx.tz_convert(NY)
            return df
        return self._retry(f)

    def expiries(self, ticker):
        return list(self._retry(lambda: self.yf.Ticker(ticker).options))

    def chain(self, ticker, expiry, right):
        oc = self._retry(lambda: self.yf.Ticker(ticker).option_chain(expiry))
        df = (oc.calls if right == "C" else oc.puts).copy()
        return df[["contractSymbol", "strike", "bid", "ask", "impliedVolatility", "openInterest"]]

    def quote(self, ticker, expiry, right, symbol):
        df = self.chain(ticker, expiry, right)
        row = df[df.contractSymbol == symbol]
        if row.empty:
            return None
        r = row.iloc[0]
        return float(r.bid or 0), float(r.ask or 0)


# ─────────────────────────── indicators / signal ───────────────────────────
def indicators(df):
    t = df.index.time
    df = df[(t >= dtime(9, 30)) & (t < dtime(16, 0))].copy()
    df["day"] = df.index.date
    tp = (df.high + df.low + df.close) / 3
    df["vwap"] = (tp * df.volume).groupby(df.day).cumsum() / df.volume.groupby(df.day).cumsum().replace(0, np.nan)
    df["ema9"] = df.close.ewm(span=9, adjust=False).mean()
    return df


def latest_signal(df, now):
    """Return (+1 bullish / -1 bearish / 0, bar_time, price) for the newest COMPLETED bar today."""
    df = df[df.index + pd.Timedelta(minutes=BAR_MIN) <= now]      # drop the bar still forming
    today = df[df.day == now.date()]
    if len(today) < 2:
        return 0, None, None
    prev, last = today.iloc[-2], today.iloc[-1]
    sig = 0
    if prev.ema9 <= prev.vwap and last.ema9 > last.vwap:
        sig = 1
    elif prev.ema9 >= prev.vwap and last.ema9 < last.vwap:
        sig = -1
    return sig, today.index[-1], float(last.close)


# ─────────────────────────── option selection ───────────────────────────
def bs_delta(S, K, T, iv, right):
    if T <= 0 or iv <= 0:
        return 1.0 if (right == "C" and S > K) or (right == "P" and S < K) else 0.0
    d1 = (math.log(S / K) + (RISK_FREE + iv * iv / 2) * T) / (iv * math.sqrt(T))
    nd1 = 0.5 * (1 + math.erf(d1 / math.sqrt(2)))
    return nd1 if right == "C" else nd1 - 1


def pick_contract(data, ticker, right, spot, now, rules):
    exps = sorted(data.expiries(ticker))
    exp = next((e for e in exps if (date.fromisoformat(e) - now.date()).days >= rules["min_dte"]), None)
    if exp is None:
        return None, "no expiry"
    expiry_dt = datetime.combine(date.fromisoformat(exp), dtime(16, 0), NY)
    T = max((expiry_dt - now).total_seconds(), 60) / (365 * 24 * 3600)
    ch = data.chain(ticker, exp, right)
    ch = ch[(ch.ask > 0) & (ch.bid > 0) & (ch.openInterest.fillna(0) >= MIN_OPEN_INTEREST)].copy()
    mid = (ch.bid + ch.ask) / 2
    ch = ch[(ch.ask - ch.bid) / mid <= MAX_SPREAD_PCT]
    if ch.empty:
        return None, "no liquid contracts"
    ch["delta"] = [abs(bs_delta(spot, k, T, iv if iv and iv > 0.01 else 0.4, right))
                   for k, iv in zip(ch.strike, ch.impliedVolatility)]
    ch = ch[(ch.delta > 0.05) & (ch.delta < 0.70)]
    if ch.empty:
        return None, "no contracts in delta range"
    best = ch.iloc[(ch.delta - rules["target_delta"]).abs().argsort()].iloc[0]
    return {"symbol": best.contractSymbol, "expiry": exp, "strike": float(best.strike),
            "bid": float(best.bid), "ask": float(best.ask), "delta": round(float(best.delta), 2)}, None


# ─────────────────────────── trading actions ───────────────────────────
def open_position(data, ticker, direction, spot, now, positions, meta):
    right = "C" if direction == 1 else "P"
    c, err = pick_contract(data, ticker, right, spot, now, TICKERS[ticker])
    if c is None:
        log(f"{ticker}: signal but no contract ({err})")
        return
    qty = int(DOLLARS_PER_TRADE // (c["ask"] * 100))
    if qty < 1:
        log(f"{ticker}: one contract costs ${c['ask']*100:,.0f} > ${DOLLARS_PER_TRADE} - skipped")
        return
    positions[ticker] = {**c, "right": right, "qty": qty, "entry": c["ask"],
                         "entry_time": now.isoformat(), "spot_at_entry": spot}
    day = meta.setdefault(str(now.date()), {"trades": {}, "pnl": 0.0})
    day["trades"][ticker] = day["trades"].get(ticker, 0) + 1
    notify(f"🟢 BUY {qty}x {ticker} {c['expiry']} {c['strike']:g}{right} @ ${c['ask']:.2f}\n"
           f"cost ${qty*c['ask']*100:,.0f} | delta {c['delta']} | {ticker} ${spot:.2f}\n"
           f"stop ${c['ask']*(1-STOP_PCT):.2f} / target ${c['ask']*(1+TARGET_PCT):.2f}")


def close_position(ticker, bid, reason, now, positions, meta):
    p = positions.pop(ticker)
    pnl = (bid - p["entry"]) * 100 * p["qty"]
    ret = (bid / p["entry"] - 1) * 100
    meta.setdefault(str(now.date()), {"trades": {}, "pnl": 0.0})["pnl"] += pnl
    append_trade({"date": now.date(), "ticker": ticker, "contract": p["symbol"],
                  "right": p["right"], "strike": p["strike"], "expiry": p["expiry"], "qty": p["qty"],
                  "entry_time": p["entry_time"], "exit_time": now.isoformat(),
                  "entry": p["entry"], "exit": bid, "pnl": round(pnl, 2),
                  "return_pct": round(ret, 1), "exit_reason": reason})
    icon = "✅" if pnl > 0 else "🔴"
    notify(f"{icon} SELL {p['qty']}x {ticker} {p['strike']:g}{p['right']} @ ${bid:.2f} ({reason})\n"
           f"P&L ${pnl:+,.0f} ({ret:+.1f}%)")


def daily_summary(now, meta):
    if not TRADES_FILE.exists():
        notify(f"📊 {now.date()} summary: no trades today.")
        return
    tr = pd.read_csv(TRADES_FILE)
    tr = tr[tr.date == str(now.date())]
    if tr.empty:
        notify(f"📊 {now.date()} summary: no trades today.")
        return
    wins = (tr.pnl > 0).sum()
    lines = [f"📊 {now.date()} summary: {len(tr)} trades, {wins} wins, P&L ${tr.pnl.sum():+,.0f}"]
    for tk, g in tr.groupby("ticker"):
        lines.append(f"  {tk}: {len(g)} trades, ${g.pnl.sum():+,.0f}")
    allt = pd.read_csv(TRADES_FILE)
    lines.append(f"All-time: {len(allt)} trades, win {(allt.pnl > 0).mean()*100:.0f}%, "
                 f"P&L ${allt.pnl.sum():+,.0f}")
    notify("\n".join(lines))


# ─────────────────────────── main cycle ───────────────────────────
def run_cycle(data, now=None):
    now = now or datetime.now(NY)
    positions = load_json(POS_FILE, {})
    meta = load_json(META_FILE, {})
    today = str(now.date())
    day = meta.setdefault(today, {"trades": {}, "pnl": 0.0})
    t = now.time()

    if now.weekday() >= 5 or t < dtime(9, 30) or t > dtime(16, 5):
        log("market closed - nothing to do")
        return

    # 1) manage open positions
    for tk in list(positions):
        p = positions[tk]
        q = data.quote(tk, p["expiry"], p["right"], p["symbol"])
        if q is None or q[0] <= 0:
            log(f"{tk}: no quote for {p['symbol']} this cycle")
            if t >= FLAT_BY:
                close_position(tk, 0.0 if q is None else q[0], "EOD_NO_BID", now, positions, meta)
            continue
        bid = q[0]
        if bid <= p["entry"] * (1 - STOP_PCT):
            close_position(tk, bid, "STOP", now, positions, meta)
        elif bid >= p["entry"] * (1 + TARGET_PCT):
            close_position(tk, bid, "TARGET", now, positions, meta)
        elif t >= FLAT_BY:
            close_position(tk, bid, "EOD", now, positions, meta)

    # 2) signals
    if t < FLAT_BY:
        for tk in TICKERS:
            try:
                df = indicators(data.bars(tk))
            except Exception as e:
                log(f"{tk}: data error {e}")
                continue
            sig, bar_t, spot = latest_signal(df, now)
            seen_key = f"last_bar_{tk}"
            if bar_t is None or meta.get(seen_key) == str(bar_t):
                continue
            meta[seen_key] = str(bar_t)
            if sig == 0:
                continue
            log(f"{tk}: {'BULLISH' if sig == 1 else 'BEARISH'} cross on {bar_t:%H:%M} bar @ ${spot:.2f}")

            # opposite cross closes an open position on the other side
            if tk in positions and (positions[tk]["right"] == "C") != (sig == 1):
                q = data.quote(tk, positions[tk]["expiry"], positions[tk]["right"], positions[tk]["symbol"])
                close_position(tk, q[0] if q else 0.0, "REVERSE", now, positions, meta)

            if tk in positions:
                continue
            open_t = (datetime.combine(now.date(), dtime(9, 30)) + timedelta(minutes=SKIP_OPEN_MIN)).time()
            if bar_t.time() < open_t or t > LAST_ENTRY:
                log(f"{tk}: outside entry window - skipped")
            elif day["trades"].get(tk, 0) >= MAX_TRADES_PER_TICKER_PER_DAY:
                log(f"{tk}: daily trade cap reached - skipped")
            elif day["pnl"] <= -DAILY_LOSS_LIMIT:
                log("daily loss limit hit - no new trades")
            else:
                open_position(data, tk, sig, spot, now, positions, meta)

    # 3) end-of-day summary once
    if t >= FLAT_BY and not day.get("summary_sent") and not positions:
        daily_summary(now, meta)
        day["summary_sent"] = True

    # keep meta small: last 10 days only
    for k in sorted(k for k in meta if k[:2] == "20")[:-10]:
        meta.pop(k)
    save_json(POS_FILE, positions)
    save_json(META_FILE, meta)


if __name__ == "__main__":
    if "--test-alert" in sys.argv:
        notify("👋 EMA9/VWAP options agent is connected.")
        sys.exit(0)
    run_cycle(YahooData())
