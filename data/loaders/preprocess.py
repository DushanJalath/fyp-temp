"""
data/loaders/preprocess.py

Preprocessing pipeline for both Gold-price and Forex datasets.

This module handles all raw data cleaning and preparation before
text-time series alignment. Each function is dataset-specific
because the two datasets have very different raw formats.

DATASET OVERVIEW:

GOLD DATASET:
  Price data : data/raw/gold_price_19_24.csv
               - 1279 rows, 2019-01-02 → 2023-12-01
               - Date format: MM/DD/YYYY (four-digit year)
               - Sorted DESCENDING (newest first) → must reverse
               - 15 missing values in Vol_K column (fill with median)

  Event data : data/raw/economic_calendar_19_24.csv
               - 1876 events, 2019-01-01 → 2023-12-01
               - Date format: MM/DD/YY (two-digit year) ← DIFFERENT!
               - Countries: CA, CN, EA, GB, JP, RU, US
               - Columns: Day, Date, Hour, Country, Event,
                          Actual, Previous, Consensus, Forecast

FOREX DATASET:
  Price data : data/raw/Foreign_Exchange_Rates.csv
               - 5217 rows, 2000-01-03 → 2019-12-31
               - 198 "ND" (no data) values per currency → forward fill
               - We only use: EUR/US$, JPY/US$, GBP/US$

  Event data : data/raw/D2011-13.csv  (comma-separated, no header)
               data/raw/D2014-18.csv  (semicolon-separated, no header)
               data/raw/D2019-21.csv  (semicolon-separated, no header)
               - Must be merged into one calendar
               - Filter to: United States, United Kingdom, Japan only
               - Usable overlap with forex rates: 2011-01-01 → 2019-12-31

Column structure of D-series files (no header):
  Col 0: Date        e.g. "2019/01/01"
  Col 1: Time        e.g. "19:00:00"
  Col 2: Country     e.g. "United States"
  Col 3: Volatility  e.g. "High Volatility Expected"
  Col 4: Event       e.g. "ISM Manufacturing PMI"
  Col 5: Assessment  e.g. "Better Than Expected"
  Col 6: Unit        e.g. "%", "B", "K", "M"
  Col 7: Actual      e.g. "72.5"
  Col 8: Consensus   e.g. "69.5"
  Col 9: Prior       e.g. "69.5"

"""

import os
import pandas as pd
import numpy as np


# 
#  SECTION 1: GOLD DATASET PREPROCESSING
# 

def load_gold_price(path: str) -> pd.DataFrame:
    """
    Load and clean the gold price CSV file.

    Raw file characteristics:
    - Sorted in DESCENDING order (newest row first) → we reverse it
    - Date format: MM/DD/YYYY (four-digit year)
    - 15 missing values in Vol_K column → filled with column median
    - We keep only 'Date' and 'Price' (closing price) as per the paper.
      The paper uses only the daily closing price as the target variable.

    Args:
        path (str): Path to gold_price_19_24.csv

    Returns:
        pd.DataFrame: Cleaned dataframe with columns ['Date', 'Price']
                      sorted chronologically (ascending dates).
    """
    df = pd.read_csv(path)

    # ── Standardise column names 
    df.columns = [col.strip() for col in df.columns]

    # ── Parse date 
    # Format is MM/DD/YYYY (four-digit year) e.g. "12/01/2023"
    df['Date'] = pd.to_datetime(df['Date'], format='%m/%d/%Y')

    # ── Sort ascending (raw file is newest-first, we need oldest-first) ───
    df = df.sort_values('Date').reset_index(drop=True)

    # ── Handle missing Vol_K (15 nulls) 
    # Using median fill — more robust than mean for financial data
    if 'Vol_K' in df.columns:
        median_vol = df['Vol_K'].median()
        df['Vol_K'] = df['Vol_K'].fillna(median_vol)

    # ── Keep only what the model needs: Date + closing Price 
    # The MM-iTransformer paper uses only the closing price for gold
    df = df[['Date', 'Price']].copy()

    print(f"[Gold Price] Loaded: {len(df)} rows | "
          f"{df['Date'].min().date()} → {df['Date'].max().date()}")

    return df


def load_gold_events(path: str) -> pd.DataFrame:
    """
    Load and clean the economic calendar for the gold dataset.

    Raw file characteristics:
    - Date format: MM/DD/YY (TWO-digit year) e.g. "01/01/19" → 2019
      This is DIFFERENT from the gold price file (four-digit year).
      Python's %y directive handles two-digit years: 00-68 → 2000-2068.
    - Countries: CA, CN, EA, GB, JP, RU, US (all kept for gold)
    - Many null values in Actual, Previous, Consensus, Forecast columns
      → replaced with "N/A" for text generation.

    Text generation follows the MM-iTransformer paper format:
      "On {date}, {country} reported {event}.
       Actual: {actual}, Previous: {previous}."

    Args:
        path (str): Path to economic_calendar_19_24.csv

    Returns:
        pd.DataFrame: Cleaned dataframe with columns ['Date', 'text']
                      One row per event (multiple events can share a date).
    """
    df = pd.read_csv(path)
    df.columns = [col.strip() for col in df.columns]

    # ── Parse date ────────────────────────────────────────────────────────
    # Format is MM/DD/YY (two-digit year) e.g. "01/01/19"
    # %y = two-digit year (00-68 interpreted as 2000-2068)
    df['Date'] = pd.to_datetime(df['Date'], format='%m/%d/%y')

    # ── Fill nulls before text generation ────────────────────────────────
    # Null values in Actual/Previous mean the data wasn't released yet
    # or wasn't recorded. We replace with "N/A" so text is always complete.
    for col in ['Actual', 'Previous', 'Consensus', 'Forecast']:
        if col in df.columns:
            df[col] = df[col].fillna('N/A')

    # ── Generate natural language text per event 
    # This matches the template used in the MM-iTransformer paper:
    # "On 01/01/19, the Caixin Manufacturing PMI for December was
    #  reported at 49.70, down from the previous value of 50.20."
    def generate_gold_text(row) -> str:
        return (
            f"On {row['Date'].strftime('%Y-%m-%d')}, "
            f"{row['Country']} reported {row['Event']}. "
            f"Actual: {row['Actual']}, "
            f"Previous: {row['Previous']}."
        )

    df['text'] = df.apply(generate_gold_text, axis=1)

    # ── Keep only what alignment need
    df = df[['Date', 'text']].copy()

    print(f"[Gold Events] Loaded: {len(df)} events | "
          f"{df['Date'].min().date()} → {df['Date'].max().date()}")

    return df



#  SECTION 2: FOREX DATASET PREPROCESSING


def load_forex_rates(path: str) -> pd.DataFrame:
    """
    Load and clean the Foreign Exchange Rates dataset.

    Raw file characteristics:
    - Date column is named 'Time Serie' (not 'Date') → rename it
    - Has a spurious 'Unnamed: 0' index column → dropped
    - 198 "ND" (No Data) values in each currency column.
      These appear on non-trading days where rates were not recorded.
      → Replace "ND" with NaN using pd.to_numeric(errors='coerce'),
        then forward-fill (carry last known rate forward).
      Forward-fill is the standard practice for financial time series gaps.
    - We keep only EUR, JPY, GBP (as per the MM-iTransformer paper)
    - Usable range: 2011-01-01 → 2019-12-31 (overlap with D-series)

    Args:
        path (str): Path to Foreign_Exchange_Rates.csv

    Returns:
        pd.DataFrame: Cleaned dataframe with columns:
                      ['Date', 'EUR_USD', 'JPY_USD', 'GBP_USD']
                      filtered to 2011-01-01 → 2019-12-31.
    """
    df = pd.read_csv(path)
    df.columns = [col.strip() for col in df.columns]

    # ── Drop spurious index column ─────────────────────────────────────────
    if 'Unnamed: 0' in df.columns:
        df.drop(columns=['Unnamed: 0'], inplace=True)

    # ── Rename date column ────────────────────────────────────────────────
    df.rename(columns={'Time Serie': 'Date'}, inplace=True)
    df['Date'] = pd.to_datetime(df['Date'])

    # ── Select only the three currencies used in the paper ────────────────
    currency_map = {
        'EURO AREA - EURO/US$':                       'EUR_USD',
        'JAPAN - YEN/US$':                            'JPY_USD',
        'UNITED KINGDOM - UNITED KINGDOM POUND/US$':  'GBP_USD',
    }
    df = df[['Date'] + list(currency_map.keys())].copy()
    df.rename(columns=currency_map, inplace=True)

    # ── Handle "ND" (No Data) values ──────────────────────────────────────
    # pd.to_numeric with errors='coerce' converts any non-numeric
    # string (like "ND") to NaN, which we then forward-fill.
    for col in ['EUR_USD', 'JPY_USD', 'GBP_USD']:
        df[col] = pd.to_numeric(df[col], errors='coerce')
        df[col] = df[col].ffill()

    # ── Filter to overlap with D-series event calendar ────────────────────
    # D-series starts 2011-01-01; forex rates end 2019-12-31
    df = df[(df['Date'] >= '2011-01-01') & (df['Date'] <= '2019-12-31')]
    df = df.sort_values('Date').reset_index(drop=True)

    print(f"[Forex Rates] Loaded: {len(df)} rows | "
          f"{df['Date'].min().date()} → {df['Date'].max().date()}")

    return df


def load_forex_events(
    path_2011_13: str,
    path_2014_18: str,
    path_2019_21: str,
) -> pd.DataFrame:
    """
    Load, merge, and clean the three D-series economic event files.

    The three files cover different time periods and have slightly
    different separators, but identical column structures (no headers):

      D2011-13.csv : comma-separated,     2011-01-01 → 2013-12-31
      D2014-18.csv : semicolon-separated,  2014-01-01 → 2018-12-31
      D2019-21.csv : semicolon-separated,  2019-01-01 → 2021-04-26

    Column positions (no header in any file):
      0: Date  | 1: Time   | 2: Country    | 3: Volatility | 4: Event
      5: Assessment | 6: Unit | 7: Actual | 8: Consensus  | 9: Prior

    Processing steps:
      1. Load each file with the correct separator
      2. Assign column names (no headers in raw files)
      3. Strip whitespace from all string columns (raw has trailing spaces)
      4. Merge all three into one DataFrame
      5. Filter to only United States, United Kingdom, Japan
         (these countries directly drive EUR, GBP, JPY movements)
      6. Filter dates to 2011-01-01 → 2019-12-31 (forex overlap window)
      7. Generate natural language event descriptions

    Args:
        path_2011_13 (str): Path to D2011-13.csv
        path_2014_18 (str): Path to D2014-18.csv
        path_2019_21 (str): Path to D2019-21.csv

    Returns:
        pd.DataFrame: Cleaned dataframe with columns ['Date', 'text']
                      One row per event (multiple events per date exist).
    """

    # ── Column names for all three files (none have headers) ──────────────
    col_names = [
        'Date', 'Time', 'Country', 'Volatility', 'Event',
        'Assessment', 'Unit', 'Actual', 'Consensus', 'Prior'
    ]

    # ── Load each file with its correct separator ──────────────────────────
    d1 = pd.read_csv(
        path_2011_13, header=None, sep=',',
        names=col_names, encoding='utf-8', on_bad_lines='skip'
    )
    d2 = pd.read_csv(
        path_2014_18, header=None, sep=';',
        names=col_names, encoding='utf-8', on_bad_lines='skip'
    )
    d3 = pd.read_csv(
        path_2019_21, header=None, sep=';',
        names=col_names, encoding='utf-8', on_bad_lines='skip'
    )

    print(f"[Forex Events] D2011-13: {len(d1)} rows | "
          f"D2014-18: {len(d2)} rows | D2019-21: {len(d3)} rows")

    # ── Merge all three into one calendar ─────────────────────────────────
    df = pd.concat([d1, d2, d3], ignore_index=True)

    # ── Strip whitespace from all string columns ──────────────────────────
    # Raw files have trailing spaces: "United Kingdom    " → "United Kingdom"
    for col in ['Country', 'Volatility', 'Event', 'Assessment', 'Unit']:
        df[col] = df[col].astype(str).str.strip()

    # ── Parse date ────────────────────────────────────────────────────────
    # Format is YYYY/MM/DD e.g. "2019/01/01"
    df['Date'] = pd.to_datetime(df['Date'], format='%Y/%m/%d', errors='coerce')
    df = df.dropna(subset=['Date'])  # drop any unparseable rows

    # ── Filter to relevant countries ──────────────────────────────────────
    # US drives EUR; UK drives GBP; Japan drives JPY
    relevant_countries = {'United States', 'United Kingdom', 'Japan'}
    df = df[df['Country'].isin(relevant_countries)].copy()

    # ── Filter date range to match forex rates overlap ─────────────────────
    df = df[(df['Date'] >= '2011-01-01') & (df['Date'] <= '2019-12-31')]
    df = df.sort_values('Date').reset_index(drop=True)

    # ── Fill nulls before text generation ─────────────────────────────────
    for col in ['Actual', 'Consensus', 'Prior', 'Assessment', 'Volatility']:
        df[col] = df[col].fillna('N/A').replace('nan', 'N/A')

    # ── Generate natural language text per event ──────────────────────────
    # Follows the MM-iTransformer paper template exactly:
    # "On 2011-01-03, in United States, the 'ISM Manufacturing Prices'
    #  was reported. The current value is 72.5, previously it was 69.5.
    #  The degree of volatility is Low Volatility Expected,
    #  as it is considered 'Better Than Expected'."
    def generate_forex_text(row) -> str:
        return (
            f"On {row['Date'].strftime('%Y-%m-%d')}, "
            f"in {row['Country']}, "
            f"the '{row['Event']}' was reported. "
            f"Actual: {row['Actual']}, Prior: {row['Prior']}. "
            f"Volatility: {row['Volatility']}. "
            f"Assessment: {row['Assessment']}."
        )

    df['text'] = df.apply(generate_forex_text, axis=1)

    # ── Keep only what alignment needs ────────────────────────────────────
    df = df[['Date', 'text']].copy()

    print(f"[Forex Events] After filter — {len(df)} events | "
          f"{df['Date'].min().date()} → {df['Date'].max().date()}")
    print(f"               (US + UK + Japan only, 2011–2019)")

    return df


# ══════════════════════════════════════════════════════════════
#  SECTION 3: SHARED SAVE UTILITY
# ══════════════════════════════════════════════════════════════

def save_processed(df: pd.DataFrame, path: str) -> None:
    """
    Save a processed DataFrame to CSV.

    Args:
        df   (pd.DataFrame): The processed dataset to save.
        path (str)         : Output file path (directory created if absent).
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)
    print(f"[Saved] {path}  ({len(df)} rows, {len(df.columns)} columns)")