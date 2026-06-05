"""
run_preprocessing.py
====================
Master script that runs the full preprocessing pipeline for
both the Gold-price and Forex datasets.

Run this ONCE before any training. It reads raw CSVs from data/raw/,
processes and aligns them, and saves final CSVs to data/processed/.

HOW TO RUN:
    cd MM-iTransformer-Research
    python run_preprocessing.py

OUTPUT FILES:
    data/processed/gold_final.csv    ← Gold price + aligned event text
    data/processed/forex_final.csv   ← EUR/JPY/GBP + aligned event text

    Both files have the same structure:
      - 'Date' column
      - Numerical price column(s)
      - 'text' column (single-day event text or "No news")
      - 'text_window' column (3-day rolling window text)

WHAT HAPPENS STEP BY STEP:
    Gold pipeline:
      1. Load gold_price_19_24.csv      → clean price data
      2. Load economic_calendar_19_24.csv → clean event data + generate text
      3. Group events by date            → one text string per date
      4. Left-join onto price data       → fill gaps with "No news"
      5. Add 3-day text window           → for your research experiments
      6. Save to data/processed/gold_final.csv

    Forex pipeline:
      1. Load Foreign_Exchange_Rates.csv → EUR, JPY, GBP rates (2011-2019)
      2. Load D2011-13.csv + D2014-18.csv + D2019-21.csv
                                         → merge 3 event calendars
                                         → filter to US + UK + Japan
                                         → generate text per event
      3. Group events by date            → one text string per date
      4. Left-join onto forex rates      → fill gaps with "No news"
      5. Add 3-day text window           → for your research experiments
      6. Save to data/processed/forex_final.csv
"""

import sys
import os

# ── Add project root to Python path ───────────────────────────────────────
# This allows  `from data.loaders.preprocess import ...`
# when running from the project root directory
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from preprocess import (
    load_gold_price,
    load_gold_events,
    load_forex_rates,
    load_forex_events,
    save_processed,
)
from align_text_ts import (
    group_events,
    align_with_ts,
    add_text_window,
)


# ══════════════════════════════════════════════════════════════
#  RAW DATA PATHS
#  Change these if your raw files are in a different location
# ══════════════════════════════════════════════════════════════

# Gold dataset paths
GOLD_PRICE_PATH  = "data/raw/gold_price_19_24.csv"
GOLD_EVENTS_PATH = "data/raw/economic_calendar_19_24.csv"

# Forex dataset paths
FOREX_RATES_PATH    = "data/raw/Foreign_Exchange_Rates.csv"
FOREX_D2011_13_PATH = "data/raw/D2011-13.csv"
FOREX_D2014_18_PATH = "data/raw/D2014-18.csv"
FOREX_D2019_21_PATH = "data/raw/D2019-21.csv"

# Output paths
GOLD_OUTPUT_PATH  = "data/processed/gold_final.csv"
FOREX_OUTPUT_PATH = "data/processed/forex_final.csv"

# Text window size for the rolling window column
# 3 means: today + 2 previous days of text
TEXT_WINDOW_SIZE = 3


# ══════════════════════════════════════════════════════════════
#  GOLD PIPELINE
# ══════════════════════════════════════════════════════════════

def run_gold_pipeline() -> None:
    """
    Full preprocessing pipeline for the Gold-price dataset.

    Input files:
      - gold_price_19_24.csv       : daily gold closing prices
      - economic_calendar_19_24.csv: economic events with country/event/actual

    Output:
      - data/processed/gold_final.csv
        Columns: Date | Price | text | text_window
    """

    print("\n" + "=" * 60)
    print("  GOLD PIPELINE")
    print("=" * 60)

    # ── Step 1: Load and clean price data ─────────────────────────────────
    print("\n[Step 1] Loading gold price data...")
    gold = load_gold_price(GOLD_PRICE_PATH)

    # ── Step 2: Load and clean event data ─────────────────────────────────
    print("\n[Step 2] Loading economic calendar events...")
    gold_events = load_gold_events(GOLD_EVENTS_PATH)

    # ── Step 3: Group events by date ──────────────────────────────────────
    # Multiple events on same day are concatenated into one text string
    print("\n[Step 3] Grouping events by date...")
    gold_events_grouped = group_events(gold_events)
    print(f"         Unique event dates: {len(gold_events_grouped)}")

    # ── Step 4: Align text with time series ───────────────────────────────
    # Left join: every trading day kept, text attached where available,
    # "No news" fills in for days without events
    print("\n[Step 4] Aligning text with gold price series...")
    gold_final = align_with_ts(gold, gold_events_grouped)

    # Verify alignment quality
    no_news_count = (gold_final['text'] == 'No news').sum()
    news_count    = (gold_final['text'] != 'No news').sum()
    print(f"         Days with events : {news_count}")
    print(f"         Days with no news: {no_news_count}")

    # ── Step 5: Add rolling text window ───────────────────────────────────
    # This creates 'text_window' column for your adaptive influence research
    print(f"\n[Step 5] Adding {TEXT_WINDOW_SIZE}-day text window...")
    gold_final = add_text_window(gold_final, window=TEXT_WINDOW_SIZE)

    # ── Step 6: Save ──────────────────────────────────────────────────────
    print(f"\n[Step 6] Saving processed gold dataset...")
    save_processed(gold_final, GOLD_OUTPUT_PATH)

    # ── Final summary ─────────────────────────────────────────────────────
    print(f"\n[Gold Summary]")
    print(f"  Rows       : {len(gold_final)}")
    print(f"  Date range : {gold_final['Date'].min().date()} → "
          f"{gold_final['Date'].max().date()}")
    print(f"  Columns    : {list(gold_final.columns)}")
    print(f"  Sample text: {gold_final['text'].iloc[5][:80]}...")


# ══════════════════════════════════════════════════════════════
#  FOREX PIPELINE
# ══════════════════════════════════════════════════════════════

def run_forex_pipeline() -> None:
    """
    Full preprocessing pipeline for the Forex dataset.

    Input files:
      - Foreign_Exchange_Rates.csv: EUR, JPY, GBP daily exchange rates
      - D2011-13.csv              : economic events 2011-2013
      - D2014-18.csv              : economic events 2014-2018
      - D2019-21.csv              : economic events 2019-2021

    Output:
      - data/processed/forex_final.csv
        Columns: Date | EUR_USD | JPY_USD | GBP_USD | text | text_window
    """

    print("\n" + "=" * 60)
    print("  FOREX PIPELINE")
    print("=" * 60)

    # ── Step 1: Load and clean forex rate data ────────────────────────────
    print("\n[Step 1] Loading forex exchange rates...")
    forex = load_forex_rates(FOREX_RATES_PATH)

    # ── Step 2: Load, merge and clean D-series event data ─────────────────
    print("\n[Step 2] Loading and merging D-series event calendars...")
    forex_events = load_forex_events(
        path_2011_13=FOREX_D2011_13_PATH,
        path_2014_18=FOREX_D2014_18_PATH,
        path_2019_21=FOREX_D2019_21_PATH,
    )

    # ── Step 3: Group events by date ──────────────────────────────────────
    print("\n[Step 3] Grouping events by date...")
    forex_events_grouped = group_events(forex_events)
    print(f"         Unique event dates: {len(forex_events_grouped)}")

    # ── Step 4: Align text with time series ───────────────────────────────
    print("\n[Step 4] Aligning text with forex rate series...")
    forex_final = align_with_ts(forex, forex_events_grouped)

    no_news_count = (forex_final['text'] == 'No news').sum()
    news_count    = (forex_final['text'] != 'No news').sum()
    print(f"         Days with events : {news_count}")
    print(f"         Days with no news: {no_news_count}")

    # ── Step 5: Add rolling text window ───────────────────────────────────
    print(f"\n[Step 5] Adding {TEXT_WINDOW_SIZE}-day text window...")
    forex_final = add_text_window(forex_final, window=TEXT_WINDOW_SIZE)

    # ── Step 6: Save ──────────────────────────────────────────────────────
    print(f"\n[Step 6] Saving processed forex dataset...")
    save_processed(forex_final, FOREX_OUTPUT_PATH)

    # ── Final summary ─────────────────────────────────────────────────────
    print(f"\n[Forex Summary]")
    print(f"  Rows       : {len(forex_final)}")
    print(f"  Date range : {forex_final['Date'].min().date()} → "
          f"{forex_final['Date'].max().date()}")
    print(f"  Columns    : {list(forex_final.columns)}")
    print(f"  Sample text: {forex_final['text'].iloc[5][:80]}...")


# ══════════════════════════════════════════════════════════════
#  MAIN ENTRY POINT
# ══════════════════════════════════════════════════════════════

if __name__ == "__main__":

    print("=" * 60)
    print("  MM-iTransformer — Data Preprocessing Pipeline")
    print("=" * 60)

    # Run both pipelines
    run_gold_pipeline()
    run_forex_pipeline()

    print("\n" + "=" * 60)
    print("  Preprocessing complete.")
    print("  Outputs saved to data/processed/")
    print("=" * 60)