# Demo walkthrough script (for recording)

A narrated storyboard for a 3-4 minute screen recording of the `public-demo` branch. Everything
shown is synthetic (`DEMO_MODE=true`): fictional company names, generated prices/financials/news, and
a seeded fictional portfolio. Nothing here is real market data or a real brokerage account.

## Setup (before recording)

```bash
git checkout public-demo
python -m venv venv && source venv/bin/activate && pip install -r requirements.txt
./start_demo.sh
```

Open <http://localhost:8511> in a clean browser window (no bookmarks bar, 1280x800+ recommended).
Pick the "Sumi" (dark) or "Washi" (light) theme, whichever reads better on camera.

## Shot list

1. **Cold open — Overview tab (10s)**
   - Say: "This is StockHelpAgent101 — a personal stock research agent that scores companies, tracks
     a portfolio, and flags 'cheap and heating up' setups. Advisory only — it never places a trade."
   - Show the sidebar: portfolio total value, cash, 3 positions.
   - Click **Review** to run the holdings review; point out the ADD/HOLD/REVIEW verdicts and reasons.

2. **Signal feed (15s)**
   - Click **Scan** in the Signal feed card.
   - Say: "It scans the watchlist and a shortlist of underdog small/mid-caps for stocks that are well
     below their 52-week high with news coverage heating up — a screening aid, not a prediction."
   - Expand one "Suggested amount" idea card to show the dollar suggestion and its reasons.

3. **Analyze tab — deep dive (60-90s)**
   - Type a ticker (e.g. `NVDA`) and click **Analyze**.
   - Say: "This pulls financials, a technical setup score, valuation, and a news-buzz read into one
     verdict." Point out: investment score, opportunity score, HOLD/BUY/SELL badge, the price chart
     with MA50/MA200/RSI.
   - Scroll to the news/buzz gauge and the (optional) Linux-ecosystem footprint card if enabled.
   - Click **Log decision** once to show the "what actually happened" feedback loop, or skip if time
     is short.

4. **Plan tab (20s)**
   - Say: "The Plan tab turns a deposit into a concrete allocation: what's eligible, how much per
     name, and whether the position cap is respected."
   - Show a deposit-tier scenario.

5. **Scout tab (10s)**
   - Say: "Scout ranks the whole small/mid-cap universe by price setup alone, cheaply, to build the
     shortlist the Overview signal feed draws from."

6. **Chat tab (optional, 15s — skip if no LLM endpoint configured)**
   - Ask: "Is NVDA worth a look?" Show that every number it states came from a tool call in the same
     conversation (the tool-call trace is visible in the UI).

7. **Close (10s)**
   - Say: "Everything here — prices, financials, filings, news, the portfolio — is synthetic in this
     public demo; the real app talks to live, keyless public data sources and a read-only Robinhood
     connection with no order-placing capability at all."
   - Show the GitHub repo URL / README.

## Recording tips

- Use 1080p, 30fps; keep mouse movement slow and deliberate.
- Pause 1-2s after each click before narrating so cuts are clean if you edit later.
- Trim dead air (page load spinners) in post; the app responds in 1-3s per action.
