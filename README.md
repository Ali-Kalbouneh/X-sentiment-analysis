# X Sentiment Analysis

A Python data pipeline for collecting posts from X, measuring public sentiment over time, and comparing sentiment trends with market-price data.

The project uses **Twikit** to collect posts, **VADER** for sentiment scoring, and configurable ticker data to explore how online sentiment changes alongside market movement.

## What It Does

- Collects X posts for configurable search queries and date ranges
- Classifies each post as positive, neutral, or negative using VADER
- Aggregates sentiment distributions by day
- Optionally retrieves market-price data for a selected ticker
- Generates CSV datasets for further analysis
- Produces a visualization comparing sentiment trends with price movement

## Pipeline

```text
X Search Query
      |
      v
Twikit Collection
      |
      v
Raw Tweet Dataset
      |
      v
VADER Sentiment Scoring
      |
      v
Daily Aggregation -------- Market Data
      |                         |
      +-----------+-------------+
                  |
                  v
          CSVs + Visualization
```

## Tech Stack

- Python
- Twikit
- VADER Sentiment Analysis
- Pandas / data processing
- Market ticker data

## Quick Start

Create and activate a virtual environment, then install the dependencies:

```bash
python3.11 -m venv .venv311
source .venv311/bin/activate
pip install -r requirements.txt
```

### 1. Authenticate with X

Log in once and save the session cookies locally:

```bash
python x_sentiment_twikit.py login --cookies cookies.json
```

Credentials are supplied locally. The resulting `cookies.json` contains session information and should never be committed to source control.

### 2. Run an Analysis

```bash
python x_sentiment_twikit.py run \
  --query "(NVIDIA OR NVDA)" \
  --since 2025-10-01 --until 2025-10-09 \
  --limit 500 --ticker NVDA \
  --product Latest --cookies cookies.json \
  --out run1
```

The pipeline generates:

```text
run1_tweets_raw.csv
run1_tweets_vader.csv
run1_daily_vader.csv
run1_plot.png
```

## Design Notes

The pipeline separates collection, sentiment analysis, aggregation, and visualization so that each stage can be inspected independently. Saving intermediate datasets also makes it possible to rerun analysis or visualization without repeatedly collecting the same posts.

## Limitations

- VADER is a lexicon-based model and can struggle with sarcasm, domain-specific language, and ambiguous financial terminology.
- X collection may be affected by rate limits or platform changes.
- Correlation between sentiment and market movement should not be interpreted as causation.
- The `--until` date is exclusive.

## Future Improvements

- Compare VADER against transformer-based sentiment models
- Add sentiment-volume and engagement-weighted metrics
- Support multiple tickers and queries in one run
- Add automated evaluation of sentiment/price relationships
- Package the pipeline behind an API or interactive dashboard

## Security

Do not commit X credentials or `cookies.json`. Authentication information should remain local and outside version control.
