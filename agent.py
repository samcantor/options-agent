#!/usr/bin/env python3
"""
EMA9 / VWAP options agent  (PAPER TRADING ONLY - no broker connection)
=====================================================================
Runs in the cloud (GitHub Actions), checking every minute during US market hours.\nData: Alpaca free real-time feed if ALPACA_KEY/ALPACA_SECRET are set, else Yahoo (delayed).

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
STOP_PCT = 0.50            # disaster stop only: exit if option loses 50% of premium
TARGET_PCT = 1.00          # take profit if option doubles
BREAKEVEN_AT = 0.30        # once up 30%, the stop moves up to the entry price

# Signal rules ("confirmed trend" mode, set 30 Nov 2026 after day 1 whipsaws).
# Set SIGNAL_MODE = "cross" to go back to the original instant-cross signal.
SIGNAL_MODE = "confirmed"
CONFIRM_BARS = 2           # EMA9 must stay on the new side of VWAP for 2 closed 5-min bars
MIN_GAP_PCT = 0.0005       # ...and be at least 0.05% of price beyond VWAP (no hairline crosses)
SLOPE_BARS = 3             # EMA9 must be rising (calls) / falling (puts) over the last 3 bars
VOL_MULT = 1.2             # volume of the confirming bars >= 1.2x the 20-bar average
COOLDOWN_MIN = 30          # after a stop-out, no new trade on that ticker for 30 minutes
VWAP_EXIT = False          # exit when a 5-min bar CLOSES back on the wrong side of VWAP (tested: exits too early)
FLIP_EXIT = True           # main exit: hold until EMA9 crosses back through VWAP on a closed 5-min bar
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


class AlpacaData:
    """Alpaca free plan: real-time IEX stock bars + real-time 'indicative' option quotes.
    Needs ALPACA_KEY / ALPACA_SECRET (paper-account keys are fine)."""
    DATA = "https://data.alpaca.markets"
    TRADE = "https://paper-api.alpaca.markets"

    def __init__(self, key, secret):
        import requests
        self.s = requests.Session()
        self.s.headers.update({"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret})
        self._contracts = {}   # cache: ticker -> (fetched_date, DataFrame)

    def _get(self, url, params=None):
        for i in range(3):
            try:
                r = self.s.get(url, params=params, timeout=15)
                if r.status_code == 429:
                    time.sleep(2 * (i + 1))
                    continue
                r.raise_for_status()
                return r.json()
            except Exception as e:
                if i == 2:
                    raise
                log(f"alpaca retry: {e}")
                time.sleep(2 * (i + 1))

    def _paged(self, url, params, key, empty=None):
        out, token = [], None
        while True:
            p = dict(params)
            if token:
                p["page_token"] = token
            j = self._get(url, p)
            chunk = j.get(key)
            out.append(chunk if chunk is not None else (empty if empty is not None else []))
            token = j.get("next_page_token")
            if not token:
                return out

    def bars(self, ticker):
        start = (datetime.now(NY) - timedelta(days=5)).astimezone(ZoneInfo("UTC")).strftime("%Y-%m-%dT%H:%M:%SZ")
        pages = self._paged(f"{self.DATA}/v2/stocks/{ticker}/bars",
                            {"timeframe": f"{BAR_MIN}Min", "start": start, "feed": "iex",
                             "adjustment": "raw", "limit": 10000}, "bars")
        rows = [b for page in pages for b in page]
        df = pd.DataFrame(rows).rename(columns={"t": "time", "o": "open", "h": "high",
                                                "l": "low", "c": "close", "v": "volume"})
        df.index = pd.to_datetime(df.pop("time"), utc=True).dt.tz_convert(NY)
        return df[["open", "high", "low", "close", "volume"]]

    def _contract_table(self, ticker):
        today = datetime.now(NY).date()
        cached = self._contracts.get(ticker)
        if cached and cached[0] == today:
            return cached[1]
        pages = self._paged(f"{self.TRADE}/v2/options/contracts",
                            {"underlying_symbols": ticker, "status": "active",
                             "expiration_date_gte": str(today),
                             "expiration_date_lte": str(today + timedelta(days=10)),
                             "limit": 10000}, "option_contracts")
        df = pd.DataFrame([c for page in pages for c in page])
        df["strike"] = df.strike_price.astype(float)
        df["openInterest"] = pd.to_numeric(df.get("open_interest"), errors="coerce").fillna(0)
        df["right"] = df["type"].str[0].str.upper()
        self._contracts[ticker] = (today, df)
        return df

    def expiries(self, ticker):
        return sorted(self._contract_table(ticker).expiration_date.unique())

    def chain(self, ticker, expiry, right):
        con = self._contract_table(ticker)
        con = con[(con.expiration_date == expiry) & (con.right == right)]
        pages = self._paged(f"{self.DATA}/v1beta1/options/snapshots/{ticker}",
                            {"feed": "indicative", "type": "call" if right == "C" else "put",
                             "expiration_date": expiry, "limit": 1000}, "snapshots", empty={})
        snaps = {k: v for page in pages for k, v in page.items()}
        rows = []
        for sym, sn in snaps.items():
            q = sn.get("latestQuote") or {}
            g = sn.get("greeks") or {}
            rows.append({"contractSymbol": sym, "bid": q.get("bp", 0) or 0, "ask": q.get("ap", 0) or 0,
                         "impliedVolatility": sn.get("impliedVolatility") or 0,
                         "delta": g.get("delta")})
        q = pd.DataFrame(rows, columns=["contractSymbol", "bid", "ask", "impliedVolatility", "delta"])
        df = con[["symbol", "strike", "openInterest"]].rename(columns={"symbol": "contractSymbol"})
        return df.merge(q, on="contractSymbol", how="inner")

    def session(self, day):
        """(open, close) times for a trading day, or None if the market is shut (holiday)."""
        j = self._get(f"{self.TRADE}/v2/calendar", {"start": str(day), "end": str(day)})
        if not j or j[0].get("date") != str(day):
            return None
        return dtime.fromisoformat(j[0]["open"]), dtime.fromisoformat(j[0]["close"])

    def quote(self, ticker, expiry, right, symbol):
        j = self._get(f"{self.DATA}/v1beta1/options/quotes/latest",
                      {"symbols": symbol, "feed": "indicative"})
        q = (j.get("quotes") or {}).get(symbol)
        if not q:
            return None
        return float(q.get("bp") or 0), float(q.get("ap") or 0)


def meta_session_over():
    """True once today's end-of-day summary has gone out (covers half-days)."""
    day = load_json(META_FILE, {}).get(str(datetime.now(NY).date()), {})
    return bool(day.get("summary_sent"))


def make_data():
    k, s = os.environ.get("ALPACA_KEY"), os.environ.get("ALPACA_SECRET")
    if k and s:
        log("data source: Alpaca (real-time IEX + indicative options)")
        return AlpacaData(k, s)
    log("data source: Yahoo (delayed) - add ALPACA_KEY/ALPACA_SECRET for real-time")
    return YahooData()


# ─────────────────────────── indicators / signal ───────────────────────────
def indicators(df, close=dtime(16, 0)):
    t = df.index.time
    df = df[(t >= dtime(9, 30)) & (t < close)].copy()
    df["day"] = df.index.date
    tp = (df.high + df.low + df.close) / 3
    df["vwap"] = (tp * df.volume).groupby(df.day).cumsum() / df.volume.groupby(df.day).cumsum().replace(0, np.nan)
    df["ema9"] = df.close.ewm(span=9, adjust=False).mean()
    return df


def compute_signals(df, mode=None):
    """Signal per bar: +1 bullish, -1 bearish, 0 none. Uses only data up to that bar."""
    mode = mode or SIGNAL_MODE
    e, v, c = df.ema9, df.vwap, df.close
    first = df.day != df.day.shift(1)
    if mode == "cross":
        above = (e > v).astype(int)
        prev = above.groupby(df.day).shift(1)
        sig = pd.Series(0, index=df.index)
        sig[(above == 1) & (prev == 0)] = 1
        sig[(above == 0) & (prev == 1)] = -1
        return sig
    bull = (e > v * (1 + MIN_GAP_PCT)) & (c > v)
    bear = (e < v * (1 - MIN_GAP_PCT)) & (c < v)
    n = CONFIRM_BARS
    g = df.day
    held_bull = bull.astype(int).groupby(g).transform(lambda x: x.rolling(n).sum()) == n
    held_bear = bear.astype(int).groupby(g).transform(lambda x: x.rolling(n).sum()) == n
    before_bull = bull.groupby(g).shift(n).fillna(False).astype(bool)   # fresh: wasn't bullish just before
    before_bear = bear.groupby(g).shift(n).fillna(False).astype(bool)
    slope = e - e.groupby(g).shift(SLOPE_BARS - 1)
    vavg = df.volume.rolling(20, min_periods=5).mean().shift(n)
    vconf = df.volume.groupby(g).transform(lambda x: x.rolling(n).mean()) >= VOL_MULT * vavg
    sig = pd.Series(0, index=df.index)
    sig[held_bull & ~before_bull & (slope > 0) & vconf] = 1
    sig[held_bear & ~before_bear & (slope < 0) & vconf] = -1
    return sig


def completed_today(df, now):
    df = df[df.index + pd.Timedelta(minutes=BAR_MIN) <= now]      # drop the bar still forming
    return df[df.day == now.date()]


def latest_signal(df, now):
    """Return (+1 / -1 / 0, bar_time, price) for the newest COMPLETED bar today."""
    df = df[df.index + pd.Timedelta(minutes=BAR_MIN) <= now]
    if len(df[df.day == now.date()]) < 2:
        return 0, None, None
    sig = compute_signals(df)
    return int(sig.iloc[-1]), df.index[-1], float(df.close.iloc[-1])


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
    feed_delta = ch["delta"] if "delta" in ch else pd.Series([None] * len(ch), index=ch.index)
    ch["delta"] = [abs(float(fd)) if fd is not None and not pd.isna(fd)
                   else abs(bs_delta(spot, k, T, iv if iv and iv > 0.01 else 0.4, right))
                   for fd, k, iv in zip(feed_delta, ch.strike, ch.impliedVolatility)]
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
    if reason in ("STOP", "VWAP_LOST", "TREND_END") and pnl < 0:
        d = meta.setdefault(str(now.date()), {"trades": {}, "pnl": 0.0})
        d.setdefault("cooldown", {})[ticker] = (now + timedelta(minutes=COOLDOWN_MIN)).isoformat()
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

    # today's session (handles holidays and half-days like Black Friday / Christmas Eve)
    sess = (dtime(9, 30), dtime(16, 0))
    if hasattr(data, "session"):
        try:
            sess = data.session(now.date())
        except Exception as e:
            log(f"calendar check failed ({e}) - assuming normal hours")
    if sess is None:
        log("market holiday - nothing to do")
        return
    close = sess[1]
    close_dt = datetime.combine(now.date(), close)
    FLAT_BY = (close_dt - timedelta(minutes=15)).time()
    LAST_ENTRY = (close_dt - timedelta(minutes=30)).time()

    if now.weekday() >= 5 or t < sess[0] or t > (close_dt + timedelta(minutes=5)).time():
        log("market closed - nothing to do")
        return

    if not day.get("hello_sent"):
        notify(f"🟢 Options agent is live for {now:%a %d %b}: session {sess[0]:%H:%M}-{close:%H:%M} ET, "
               f"data {type(data).__name__.replace('Data', '')}, watching {', '.join(TICKERS)}.")
        day["hello_sent"] = True
        save_json(META_FILE, meta)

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
        if bid >= p["entry"] * (1 + BREAKEVEN_AT) and not p.get("breakeven"):
            p["breakeven"] = True
            log(f"{tk}: up {BREAKEVEN_AT:.0%}, stop moved to entry")
        if p.get("breakeven") and bid <= p["entry"]:
            close_position(tk, bid, "BREAKEVEN", now, positions, meta)
        elif bid <= p["entry"] * (1 - STOP_PCT):
            close_position(tk, bid, "STOP", now, positions, meta)
        elif bid >= p["entry"] * (1 + TARGET_PCT):
            close_position(tk, bid, "TARGET", now, positions, meta)
        elif t >= FLAT_BY:
            close_position(tk, bid, "EOD", now, positions, meta)

    # 2) signals
    if t < FLAT_BY:
        for tk in TICKERS:
            try:
                df = indicators(data.bars(tk), close)
            except Exception as e:
                log(f"{tk}: data error {e}")
                continue
            sig, bar_t, spot = latest_signal(df, now)
            seen_key = f"last_bar_{tk}"
            if bar_t is None or meta.get(seen_key) == str(bar_t):
                continue
            meta[seen_key] = str(bar_t)
            # structure exit: a closed bar back on the wrong side of VWAP
            if tk in positions:
                last = completed_today(df, now).iloc[-1]
                is_call = positions[tk]["right"] == "C"
                reason = None
                if VWAP_EXIT and ((is_call and last.close < last.vwap) or (not is_call and last.close > last.vwap)):
                    reason = "VWAP_LOST"
                if FLIP_EXIT and ((is_call and last.ema9 < last.vwap) or (not is_call and last.ema9 > last.vwap)):
                    reason = "TREND_END"
                if reason:
                    q = data.quote(tk, positions[tk]["expiry"], positions[tk]["right"], positions[tk]["symbol"])
                    close_position(tk, q[0] if q else 0.0, reason, now, positions, meta)
            if sig == 0:
                continue
            log(f"{tk}: {'BULLISH' if sig == 1 else 'BEARISH'} {SIGNAL_MODE} signal on {bar_t:%H:%M} bar @ ${spot:.2f}")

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
            elif day.get("cooldown", {}).get(tk) and now < datetime.fromisoformat(day["cooldown"][tk]):
                log(f"{tk}: cooling off after a stop until {day['cooldown'][tk][11:16]} - skipped")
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
        lines = ["👋 EMA9/VWAP options agent is connected."]
        try:
            d = make_data()
            lines.append(f"Data: {type(d).__name__.replace('Data', '')}")
            for tk, rules in TICKERS.items():
                try:
                    b = indicators(d.bars(tk))
                    last = b.iloc[-1]
                    spot = float(last.close)
                    side = "above" if last.ema9 > last.vwap else "below"
                    now = datetime.now(NY)
                    c, err = pick_contract(d, tk, "C", spot, now, rules)
                    opt = (f"{c['expiry']} {c['strike']:g}C {c['bid']:.2f}/{c['ask']:.2f} d{c['delta']}"
                           if c else f"no option ({err})")
                    if c:  # exercise the live re-quote used for exits
                        q = d.quote(tk, c["expiry"], "C", c["symbol"])
                        opt += f" | requote {'OK' if q and q[0] > 0 else 'FAILED'}"
                    lines.append(f"{tk} ${spot:.2f} (last bar {b.index[-1]:%a %H:%M}), EMA9 {side} VWAP | {opt}")
                except Exception as e:
                    lines.append(f"{tk}: ERROR {e}")
            if hasattr(d, "session"):
                nxt = datetime.now(NY).date()
                for _ in range(7):
                    nxt += timedelta(days=1)
                    ss = d.session(nxt)
                    if ss:
                        lines.append(f"Calendar OK: next session {nxt:%a %d %b} {ss[0]:%H:%M}-{ss[1]:%H:%M} ET")
                        break
                xmas = d.session(date(2026, 12, 24))
                lines.append(f"Christmas Eve: {xmas[0]:%H:%M}-{xmas[1]:%H:%M} ET" if xmas else "Christmas Eve: closed")
        except Exception as e:
            lines.append(f"data check failed: {e}")
        save_json(STATE_DIR / "health.json", {"checked": datetime.now(NY).isoformat(), "result": lines})
        notify("\n".join(lines))
        sys.exit(0)
    data = make_data()
    if "--should-continue" in sys.argv:
        # exit 0 if another run should be started (market still open today), else 1
        now = datetime.now(NY)
        sess = data.session(now.date()) if hasattr(data, "session") else (dtime(9, 30), dtime(16, 0))
        ok = (now.weekday() < 5 and sess is not None and not meta_session_over()
              and now.time() < (datetime.combine(now.date(), sess[1]) - timedelta(minutes=16)).time())
        log(f"continue: {ok}")
        sys.exit(0 if ok else 1)
    if "--loop" in sys.argv:
        # run a cycle every minute for ~62 minutes (GitHub starts a fresh run each hour)
        minutes = int(os.environ.get("LOOP_MINUTES", "62"))
        end = time.time() + minutes * 60
        while time.time() < end:
            t0 = time.time()
            try:
                run_cycle(data)
            except Exception as e:
                log(f"cycle error: {e}")
            now = datetime.now(NY)
            if now.weekday() >= 5 or now.time() > dtime(16, 5) or meta_session_over():
                log("session over - exiting loop")
                break
            time.sleep(max(5, 60 - (time.time() - t0)))
    else:
        run_cycle(data)
