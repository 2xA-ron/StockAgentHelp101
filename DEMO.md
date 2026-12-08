# Demo walkthrough script (for recording)

A narrated storyboard for a 3-4 minute screen recording of this repository's demo. Everything shown is
synthetic (`DEMO_MODE=true`): fictional companies and tickers, generated prices, financials and
headlines, and a seeded fictional portfolio. Nothing here is real market data or a real brokerage
account, and the dashboard says so on every page.

## Setup (before recording)

```bash
python -m venv venv && venv/bin/pip install -r requirements.txt
./start_demo.sh
```

The demo keeps all of its state in memory and writes nothing to disk, so every start of `start_demo.sh`
begins from the same state and takes are repeatable. To reset between takes, stop the demo and start it
again. The script returns once the API has built the demo state and the dashboard is ready.
Open <http://localhost:8511> in a clean browser window (no bookmarks bar, 1280x800 or larger).
Pick the "Washi" (light) or "Sumi" (dark) theme, whichever reads better on camera. The choice lasts for
the browser session (it is also kept in the page's `?theme=` URL parameter).

The script below uses the interactive local demo. The hosted public demo (`docker compose -f
docker-compose.demo.yml up`, see the README) is read-only: everything below works there except the steps that
change the shared state (Scan, Snooze, Rebuild now, logging a decision, the watchlist, alert rules and editing
holdings), which are shown disabled with an explanation.

## Shot list

1. **Cold open: Overview tab (15s)**
   - Point out the "Demo · synthetic data" notice at the top.
   - Say: "StockHelpAgent101 is a personal stock research agent. It scores companies, reviews a
     portfolio, and flags 'cheap and heating up' setups. It's advisory only and never places a trade."
   - The holdings review is already filled in: HRBL is **ADD** (its setup is turning up, with room under
     its score-scaled target and the 20% hard cap), QNTX is **REVIEW** (down about 16%, past its 10%
     stop-loss), and VLMR is **HOLD** (already over the position cap).

2. **Signal feed (15s)**
   - Show the STRONG alert for CRVN from the startup scan, then expand "Suggested amount for CRVN".
   - Say: "It flags a stock only when it's well below its 52-week high and news coverage is heating
     up with a positive tone. It's a screening aid, not a prediction."
   - Optionally press **Scan** to run the check again.

3. **Plan tab (20s)**
   - Press **Build plan**. Say: "The Plan tab turns cash into a concrete allocation: what's eligible,
     how much goes to each name, and whether the position cap and cash reserve hold."
   - Show the buy ideas, and the note that VLMR is over its cap.

4. **Analyze tab (45-60s)**
   - `CRVN` is prefilled. Press **Analyze**.
   - Say: "This pulls fundamentals, a technical setup score, valuation and a news-buzz read into one
     verdict." Point out the investment and opportunity scores, the price chart with MA50, MA200 and
     RSI, and the news gauge.
   - Note that the ML view says "not available": the return model is deliberately not trained on
     synthetic prices.
   - Optionally press **Log it** to show the decision log.

5. **Scout tab (15s)**
   - Press **Scout**. Say: "Scout ranks a small/mid-cap universe by price setup to find underdogs. In
     the demo that universe is 30 fictional companies standing in for the S&P 400/600."

6. **News tab (10s)**
   - Press **Scan the wire** for CRVN: a coverage surge in the last 24 hours, with a tone score for
     every headline. The headlines are generated, and the page says so.

7. **Close (10s)**
   - Show the **Chat (off)** tab: "In the full app an assistant answers only by calling these same
     tools. It's off here, so nothing is sent to a hosted model."
   - Say: "Everything in this demo is synthetic and runs offline. The real app uses keyless public
     data sources and an optional read-only Robinhood connection, with no ability to place orders."
   - Show the GitHub repo URL and README.

## Recording tips

- Record at 1080p, 30fps, and keep mouse movement slow and deliberate.
- Pause 1-2s after each click before narrating, so cuts are clean if you edit later.
- Most actions answer in 1-3s; Build plan and Scout take a few seconds. Trim spinners in post.

## Sizing note

The demo's Review sizing previously treated remaining room under the hard position cap as the amount
available to add. That ignored the smaller conviction-scaled target, so the seeded HRBL position could
be offered five whole shares ($136.75) despite only about $37.34 of room below its target. Review now
limits an addition to the conviction target minus the existing position, then rounds down to whole
shares; for this fixture it suggests one share ($27.35). Plan intentionally keeps its fractional-dollar
allocation behavior, so its approximately $37.34 HRBL amount can differ from Review's whole-share
suggestion. This correction is confined to the demo repository; the original application implementation
is unchanged.
