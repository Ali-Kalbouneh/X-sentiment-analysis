# file: X_Sentiment_Analysis.py
# One-file pipeline: login (save cookies) + scrape with Twikit + VADER sentiment + optional price overlay.

import argparse
import getpass
import re
import time
from collections import Counter

import numpy as np
import pandas as pd
import yfinance as yf
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from twikit import Client

LABELS = ["negative", "neutral", "positive"]

def clean_text(t: str) -> str:
    t = re.sub(r"http\S+|www\.\S+", "", t)
    t = re.sub(r"@\w+", "@user", t)
    t = re.sub(r"#(\w+)", r"\1", t)
    return re.sub(r"\s+", " ", t).strip()

def vader_labels(texts: list[str]):
    sia = SentimentIntensityAnalyzer()
    comp = np.array([sia.polarity_scores(s)["compound"] for s in texts])
    bins = [-1.0, -0.05, 0.05, 1.0]
    idx = np.digitize(comp, bins) - 1
    idx = np.clip(idx, 0, 2)
    return idx, comp

def aggregate_daily(df: pd.DataFrame, idx: np.ndarray, label_col_name: str) -> pd.DataFrame:
    tmp = df.copy()
    tmp[label_col_name] = [LABELS[i] for i in idx]
    grp = tmp.groupby("day")[label_col_name].value_counts().unstack(fill_value=0)
    out = pd.DataFrame(index=grp.index, columns=LABELS).fillna(0).astype(int)
    out.update(grp.reindex(columns=LABELS, fill_value=0).astype(int))
    out["total"] = out.sum(axis=1)
    for lab in LABELS:
        out[f"{lab}_pct"] = (out[lab] / out["total"]).replace([np.nan, np.inf], 0.0)
    out.index = pd.to_datetime(out.index)
    out.sort_index(inplace=True)
    return out

def fetch_prices(ticker: str, start: str, end: str) -> pd.DataFrame:
    px = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)
    return px[["Close"]].rename(columns={"Close": f"{ticker}_close"}) if not px.empty else px

def plot_and_save(daily: pd.DataFrame, px: pd.DataFrame | None, out_prefix: str, ticker: str | None):
    import matplotlib.pyplot as plt
    plt.figure(figsize=(10, 6))
    for lab in LABELS:
        plt.plot(daily.index, daily[f"{lab}_pct"], label=f"{lab} %")
    plt.xlabel("Date"); plt.ylabel("Sentiment share"); plt.title("Daily X/Twitter Sentiment")
    plt.legend(loc="upper left")
    if px is not None and not px.empty:
        ax2 = plt.twinx()
        ax2.plot(px.index, px.iloc[:, 0], linestyle="--", alpha=0.6)
        ax2.set_ylabel(f"{ticker} price")
    plt.tight_layout()
    plt.savefig(f"{out_prefix}_plot.png", dpi=200, bbox_inches="tight")
    plt.close()

# ---- Login & cookies ----
def cmd_login(args):
    client = Client("en-US")
    user = input("X username/email/phone: ").strip()
    pwd = getpass.getpass("X password: ").strip()
    twofa = input("2FA code (blank if none): ").strip() or None
    client.login(auth_info_1=user, password=pwd, two_factor_authentication=twofa)
    client.save_cookies(args.cookies)
    print(f"Saved cookies to {args.cookies}")

# ---- Twikit scraping ----
def scrape_twikit(query: str, since: str, until: str, limit: int, cookies_path: str, product: str = "Latest") -> pd.DataFrame:
    client = Client("en-US")
    client.load_cookies(cookies_path)
    sdt = pd.to_datetime(since, utc=True)
    edt = pd.to_datetime(until, utc=True)
    q = f"{query} lang:en"
    batch = client.search_tweet(q, product=product, count=50)
    rows, got = [], 0
    while batch and got < limit:
        for t in batch:
            ts = pd.to_datetime(t.created_at).tz_convert("UTC")
            if sdt <= ts < edt:
                rows.append({"date": ts.tz_convert(None).tz_localize(None), "raw": t.full_text})
                got += 1
                if got >= limit: break
        if got >= limit: break
        try:
            batch = batch.next()
        except Exception:
            break
        time.sleep(0.7)
    df = pd.DataFrame(rows)
    if not df.empty:
        df["text"] = df["raw"].apply(clean_text)
        df["day"] = pd.to_datetime(df["date"]).dt.date
    return df

def cmd_run(args):
    print("Scraping tweets with Twikit…")
    df = scrape_twikit(args.query, args.since, args.until, args.limit, args.cookies, args.product)
    if df.empty:
        print("No tweets found (or blocked). Try a shorter window, different query, or verify cookies.")
        return
    df.to_csv(f"{args.out}_tweets_raw.csv", index=False)
    print("Scoring with VADER…")
    idx, comp = vader_labels(df["text"].tolist())
    df_lab = df.copy()
    df_lab["vader_label"] = [LABELS[i] for i in idx]
    df_lab["vader_compound"] = comp
    df_lab.to_csv(f"{args.out}_tweets_vader.csv", index=False)
    daily = aggregate_daily(df_lab, idx, "vader_label")
    daily.to_csv(f"{args.out}_daily_vader.csv")
    px = fetch_prices(args.ticker, args.since, args.until) if args.ticker else None
    print("Saving plot…")
    plot_and_save(daily, px, args.out, args.ticker)
    print("\nSaved files:")
    print(f"- {args.out}_tweets_raw.csv")
    print(f"- {args.out}_tweets_vader.csv")
    print(f"- {args.out}_daily_vader.csv")
    print(f"- {args.out}_plot.png")

def build_parser():
    p = argparse.ArgumentParser(description="X/Twitter sentiment with Twikit login + VADER.")
    sub = p.add_subparsers(required=True, dest="cmd")
    lp = sub.add_parser("login", help="Log in once and save cookies JSON.")
    lp.add_argument("--cookies", default="cookies.json")
    lp.set_defaults(func=cmd_login)
    rp = sub.add_parser("run", help="Scrape + analyze using saved cookies.")
    rp.add_argument("--query", required=True)
    rp.add_argument("--since", required=True)       # YYYY-MM-DD (UTC)
    rp.add_argument("--until", required=True)       # exclusive
    rp.add_argument("--limit", type=int, default=800)
    rp.add_argument("--ticker", default=None)
    rp.add_argument("--product", choices=["Latest", "Top"], default="Latest")
    rp.add_argument("--cookies", default="cookies.json")
    rp.add_argument("--out", default="run")
    rp.set_defaults(func=cmd_run)
    return p

def main():
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)

if __name__ == "__main__":
    main()
