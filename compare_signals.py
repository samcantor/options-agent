#!/usr/bin/env python3
"""Compare the original instant-cross signal with the confirmed-trend signal on the
last N days of 5-minute bars, measured on the underlying (stock) move.
Usage: python compare_signals.py [days]   (needs ALPACA_KEY / ALPACA_SECRET)"""
import sys
from datetime import datetime, timedelta, time as dtime
import pandas as pd
import agent

DAYS = int(sys.argv[1]) if len(sys.argv) > 1 else 60


def bars(data, tk, days):
    start = (datetime.now(agent.NY) - timedelta(days=days)).astimezone(agent.ZoneInfo("UTC")).strftime("%Y-%m-%dT%H:%M:%SZ")
    pages = data._paged(f"{data.DATA}/v2/stocks/{tk}/bars", {"timeframe": "5Min", "start": start, "feed": "iex",
                        "adjustment": "raw", "limit": 10000}, "bars")
    df = pd.DataFrame([b for p in pages for b in p]).rename(columns={"t": "time", "o": "open", "h": "high",
                                                                    "l": "low", "c": "close", "v": "volume"})
    df.index = pd.to_datetime(df.pop("time"), utc=True).dt.tz_convert(agent.NY)
    return df[["open", "high", "low", "close", "volume"]]


def simulate(df, mode, exit_mode):
    sig = agent.compute_signals(df, mode)
    trades = []
    skip_until = (datetime.combine(datetime.today(), dtime(9, 30)) + timedelta(minutes=agent.SKIP_OPEN_MIN)).time()
    for day, g in df.groupby("day"):
        s = sig.loc[g.index]
        i, pos = 0, None
        rows = list(g.itertuples())
        while i < len(rows) - 1:
            r, nxt = rows[i], rows[i + 1]
            t = r.Index.time()
            if pos:
                d = pos["d"]
                exit_now = False
                if exit_mode == "flip" and ((d == 1 and r.ema9 < r.vwap) or (d == -1 and r.ema9 > r.vwap)):
                    exit_now = True     # hold until EMA9 crosses back through VWAP
                if exit_mode == "vwap_close" and ((d == 1 and r.close < r.vwap) or (d == -1 and r.close > r.vwap)):
                    exit_now = True     # exit on the first bar closing on the wrong side of VWAP
                if t >= dtime(15, 45):
                    exit_now = True
                if exit_now:
                    px = nxt.open if t < dtime(15, 45) else r.close
                    trades.append({"day": day, "dir": d, "ret": d * (px / pos["px"] - 1) * 100,
                                   "mins": (r.Index - pos["t"]).seconds / 60})
                    pos = None
            if pos is None and s.iloc[i] != 0 and skip_until <= t <= dtime(15, 30):
                pos = {"d": int(s.iloc[i]), "px": nxt.open, "t": nxt.Index}
            i += 1
    return pd.DataFrame(trades)


def main():
    data = agent.make_data()
    rows = []
    for tk in agent.TICKERS:
        df = agent.indicators(bars(data, tk, DAYS))
        days = df.day.nunique()
        for mode, ex, n in (("cross", "flip", 0), ("confirmed", "flip", 1), ("confirmed", "flip", 2)):
            agent.CONFIRM_BARS = n or agent.CONFIRM_BARS
            tr = simulate(df, mode, ex)
            label = f"{mode}{n or ''}/{ex}"
            if tr.empty:
                rows.append([tk, label, 0, 0, None, None, None, None, None]); continue
            w, l = tr[tr.ret > 0], tr[tr.ret <= 0]
            pf = w.ret.sum() / -l.ret.sum() if len(l) and l.ret.sum() < 0 else float("inf")
            rows.append([tk, label, len(tr), round(len(tr) / days, 1), round((tr.ret > 0).mean() * 100),
                         round(tr.ret.mean(), 3), round(pf, 2), round(tr.mins.median()), round(tr.ret.sum(), 2)])
    out = pd.DataFrame(rows, columns=["ticker", "signal", "trades", "per_day", "win_%", "avg_move_%",
                                      "profit_factor", "median_mins", "total_%"])
    print(f"\n=== {DAYS} days of 5-min bars, measured on the stock move ===")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
