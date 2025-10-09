# X Sentiment Analysis (Twikit + VADER)

Scrapes tweets from X/Twitter using your **own account session** (via Twikit cookies), runs VADER sentiment, aggregates daily positive/neutral/negative shares, and optionally overlays a stock price. Saves CSVs + a PNG plot.

## Quickstart
python3.11 -m venv .venv311 && source .venv311/bin/activate
pip install -r requirements.txt

### 1) Log in once (saves cookies)
python x_sentiment_twikit.py login --cookies cookies.json
> You supply your own credentials locally; the script saves a `cookies.json` session file. **Keep it private.**

### 2) Scrape + analyze
python x_sentiment_twikit.py run \
  --query "(NVIDIA OR NVDA)" \
  --since 2025-10-01 --until 2025-10-09 \
  --limit 500 --ticker NVDA \
  --product Latest --cookies cookies.json \
  --out run1

Outputs: run1_tweets_raw.csv, run1_tweets_vader.csv, run1_daily_vader.csv, run1_plot.png.

Notes:
- `--until` is exclusive.
- Shorter date windows reduce blocks/rate limits.
- Do **not** commit `cookies.json`.
