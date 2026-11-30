# EMA9 / VWAP options agent (paper trading)

Runs in the cloud on GitHub Actions and checks every minute during US market hours (5-minute bars). It needs no Mac and no broker. **It never places real orders.** Every trade is simulated using Alpaca's free real-time data (IEX stock prices + indicative option quotes). Without Alpaca keys it falls back to delayed Yahoo data.

## What it does
| | |
|---|---|
| Tickers | SPY, MU, TSLA, SPCX (SpaceX) |
| Bullish signal | Confirmed trend: 9 EMA stays above VWAP by ≥0.05% for 2 closed 5-min bars, price above VWAP, EMA rising, volume ≥1.2× average → **buy calls** |
| Bearish signal | The mirror image → **buy puts** |
| Size | $2,500 per trade (contracts = $2,500 ÷ ask × 100, rounded down) |
| Contract | SPY: same-day expiry, ~0.30 delta. MU/TSLA/SPCX: nearest expiry ≥1 day out, ~0.40 delta. Skips illiquid strikes (spread >15%, OI <50) |
| Fills | buy at ask, sell at bid |
| Exits | Main exit: 9 EMA crosses back through VWAP on a closed bar · −50% disaster stop · +100% target · stop moves to entry once up 30% · flat by 15:45 ET |
| Guards | 30-min cooldown on a ticker after a losing exit · no entries in first 15 min or after 15:30 ET · max 4 trades per ticker per day · stops opening trades after −$2,500 on the day |
| Alerts | WhatsApp message on every buy, sell and end-of-day summary |

All settings are at the top of `agent.py`.

## Setup (≈10 minutes, can be done on a phone)
1. **Create a private GitHub repo** and upload these files (keep the `.github/workflows` folder).
2. **WhatsApp alerts (free, via CallMeBot):** follow the WhatsApp steps on callmebot.com. You add their bot number to your contacts, send it *"I allow callmebot to send me messages"*, and it replies with your API key.
3. **Repo → Settings → Secrets and variables → Actions → New secret:**
   `WHATSAPP_PHONE` (your number with country code) and `CALLMEBOT_APIKEY`, plus `ALPACA_KEY` and `ALPACA_SECRET` (paper-account API keys from alpaca.markets).
4. **Repo → Actions →** enable workflows, run **test-alert**, and check the 👋 message arrives on WhatsApp.
5. Done. From Monday it runs by itself. The trade log is in `state/trades.csv` and open positions are in `state/positions.json`.

## Known limits
- One run per hour, each checking every minute. GitHub can start a run a few minutes late, so occasionally there is a short gap at the top of the hour.
- IEX volume is a slice of total market volume, so VWAP is a close approximation of full-market VWAP.
- Indicative option quotes are derived from, not identical to, the official OPRA quotes. Alpaca's Algo Trader Plus ($99/month) gives full OPRA + all-exchange stock data with no code changes.
- Paper fills ignore partial fills and fast markets, so real results would be somewhat worse.
