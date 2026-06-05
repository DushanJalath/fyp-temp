"""
data/loaders/align_text_ts.py
==============================
Text-to-time-series alignment utilities.

After preprocessing, we have two separate DataFrames:
  1. Time series df  — one row per trading day, numerical columns
  2. Events df       — one row per economic event, 'text' column

This module handles merging them correctly.

THE ALIGNMENT PROBLEM:
  - Multiple events can happen on the SAME day → must concatenate text
  - Some trading days have NO events → fill with "No news"
  - We join on 'Date' using a LEFT join (keep all trading days,
    attach events where they exist, fill gaps with "No news")

FLOW:
  events df (many rows per date) → group_events() → one row per date
  ts df + grouped events         → align_with_ts() → final merged df
"""

import pandas as pd


def group_events(events: pd.DataFrame) -> pd.DataFrame:
    """
    Collapse the events DataFrame from one-row-per-event
    to one-row-per-date by concatenating all event texts on each date.

    Why this step is necessary:
      On a busy economic day, multiple events are released.
      For example, on 2019-01-04:
        Event 1: "Non Farm Payrolls DEC. Actual: 312K, Previous: 176K."
        Event 2: "Unemployment Rate DEC. Actual: 3.9%, Previous: 3.7%."
      Both must be combined into one text string for that date.

    Args:
        events (pd.DataFrame): Output of load_gold_events() or
                               load_forex_events(). Must have columns
                               ['Date', 'text'].

    Returns:
        pd.DataFrame: One row per unique date, with all event texts
                      for that date joined by a space.
                      Columns: ['Date', 'text']

    Example:
        Input:
          Date        | text
          2019-01-04  | "US Non Farm Payrolls..."
          2019-01-04  | "US Unemployment Rate..."
          2019-01-07  | "CA Ivey PMI..."

        Output:
          Date        | text
          2019-01-04  | "US Non Farm Payrolls... US Unemployment Rate..."
          2019-01-07  | "CA Ivey PMI..."
    """
    grouped = (
        events
        .groupby('Date')['text']
        .apply(lambda texts: " ".join(texts))
        .reset_index()
    )
    return grouped


def align_with_ts(
    ts_df: pd.DataFrame,
    events_grouped: pd.DataFrame,
) -> pd.DataFrame:
    """
    Left-join the grouped events onto the time series DataFrame by Date.

    LEFT JOIN means:
      - Every trading day in ts_df is kept (even if no event that day)
      - Events are attached where the dates match
      - Dates with no events get NaN in the 'text' column → filled with "No news"

    Why "No news" instead of dropping those rows?
      The model needs a text input for every time step.
      The MM-iTransformer paper uses "no news" as the placeholder.
      This also teaches the model that silence (no news) is itself
      a signal — markets are calm when nothing is announced.

    Args:
        ts_df          (pd.DataFrame): Time series df with 'Date' column.
        events_grouped (pd.DataFrame): Output of group_events().
                                       Must have columns ['Date', 'text'].

    Returns:
        pd.DataFrame: ts_df with an additional 'text' column.
                      All rows have a non-null 'text' value.
    """
    # Left join: keep all ts rows, attach text where available
    df = pd.merge(ts_df, events_grouped, on='Date', how='left')

    # Fill dates that had no events with the paper's placeholder phrase
    df['text'] = df['text'].fillna("No news")

    return df


def add_text_window(df: pd.DataFrame, window: int = 3) -> pd.DataFrame:
    """
    Create a rolling text window that concatenates text from the
    previous `window` days into a new 'text_window' column.

    ⭐ THIS IS DIRECTLY RELEVANT TO YOUR RESEARCH CONTRIBUTION ⭐

    Why does this matter for your project?
      Your novel contribution is learning ADAPTIVE INFLUENCE WINDOWS.
      The standard MM-iTransformer uses only the most recent day's text.
      Your model will learn which past events still matter and for how long.

      To give your model a chance to learn these patterns, you can
      optionally provide a window of past texts (e.g. last 3 days),
      and let the Temporal Influence Learner assign weights to each.

      This function generates that windowed text for experimentation.
      The 'text_window' column will be used instead of 'text' in
      the dataset class when use_text_window=True.

    Args:
        df     (pd.DataFrame): The aligned dataframe (output of align_with_ts).
                               Must have a 'text' column.
        window (int)         : Number of past days to include.
                               window=1 → only today's text (same as default)
                               window=3 → today + 2 previous days
                               window=7 → today + 6 previous days

    Returns:
        pd.DataFrame: Same df with an additional 'text_window' column
                      containing concatenated text from past `window` days.

    Example (window=3):
        Row 5 text_window = text[3] + " " + text[4] + " " + text[5]
        (previous 2 days + today)
    """
    texts = []
    text_values = df['text'].tolist()

    for i in range(len(df)):
        # Collect text from current day and up to (window-1) days before
        start = max(0, i - window + 1)
        window_texts = text_values[start: i + 1]
        texts.append(" ".join(window_texts))

    df = df.copy()
    df['text_window'] = texts

    return df