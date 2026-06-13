# =============================================================================
# data.py  —  Step 1 & 2: Download stock data and prepare it for the model
# =============================================================================
#
# WHAT THIS FILE DOES (plain English):
#   1. Downloads daily price data for 5 companies from Yahoo Finance
#   2. Adds extra "features" (technical indicators) to help the model learn
#   3. Normalises all numbers to the 0-1 range (models learn better this way)
#   4. Splits data into train / validation / test sets
#   5. Creates sliding-window sequences: "given last 30 days, predict day 31"
#
# RUN THIS FILE FIRST before anything else in the project.
# =============================================================================

import os
import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler
import pickle                     # for saving/loading Python objects to disk

# -----------------------------------------------------------------------------
# CONFIGURATION  — change these to try different companies or time windows
# -----------------------------------------------------------------------------

COMPANIES = ["AAPL", "MSFT", "JPM", "GS", "JNJ"]   # our 5 companies (nodes)

COMPANY_NAMES = {                 # human-readable names (just for printing)
    "AAPL": "Apple",
    "MSFT": "Microsoft",
    "JPM":  "JPMorgan",
    "GS":   "Goldman Sachs",
    "JNJ":  "Johnson & Johnson",
}

PERIOD      = "3y"   # how far back to download  ("1y", "2y", "5y", etc.)
SEQ_LEN     = 30     # how many past days the model looks at  (the "window")
PREDICT_LEN = 1      # how many future days we want to predict

# Train / Val / Test split ratios  (must add up to 1.0)
TRAIN_RATIO = 0.70
VAL_RATIO   = 0.15
TEST_RATIO  = 0.15

DATA_DIR    = "data"             # folder where we save downloaded files

# -----------------------------------------------------------------------------
# STEP 1 — Download raw price data
# -----------------------------------------------------------------------------

def download_data(companies=COMPANIES, period=PERIOD, data_dir=DATA_DIR):
    """
    Downloads daily OHLCV data for each company and saves it to CSV files.

    OHLCV means:
        O  = Open   price  (price at market open)
        H  = High   price  (highest price during the day)
        L  = Low    price  (lowest price during the day)
        C  = Close  price  (price at market close)  ← this is what we predict
        V  = Volume        (how many shares were traded)
    """

    os.makedirs(data_dir, exist_ok=True)   # create the 'data/' folder if needed

    raw_data = {}  # we'll store each company's DataFrame here

    print("=" * 60)
    print("STEP 1: Downloading stock data from Yahoo Finance")
    print("=" * 60)

    for ticker in companies:
        save_path = os.path.join(data_dir, f"{ticker}_raw.csv")

        # If we already downloaded it before, just load it (saves time)
        if os.path.exists(save_path):
            print(f"  {ticker} ({COMPANY_NAMES[ticker]}): loaded from cache")
            df = pd.read_csv(save_path, index_col=0, parse_dates=True)
        else:
            print(f"  {ticker} ({COMPANY_NAMES[ticker]}): downloading ...")
            # yf.download returns a DataFrame with columns: Open, High, Low, Close, Volume
            df = yf.download(ticker, period=period, auto_adjust=True, progress=False)

            # yfinance sometimes returns MultiIndex columns — flatten them
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)

            df.to_csv(save_path)  # cache to disk

        raw_data[ticker] = df
        print(f"    → {len(df)} trading days downloaded "
              f"({df.index[0].date()} to {df.index[-1].date()})")

    print()
    return raw_data


# -----------------------------------------------------------------------------
# STEP 2a — Add technical indicators (extra features for the model)
# -----------------------------------------------------------------------------

def add_technical_indicators(df):
    """
    Takes a single company's OHLCV DataFrame and adds calculated columns.

    Why? The raw Close price alone doesn't tell the model about momentum,
    trends, or volatility.  These indicators give the model richer signals.

    Indicators we add:
        SMA_10      Simple Moving Average over 10 days
                    (average close price of last 10 days)
        SMA_30      Simple Moving Average over 30 days
        EMA_10      Exponential Moving Average — like SMA but recent days
                    count more
        Return_1    Today's % change from yesterday
        Return_5    5-day % change (weekly momentum)
        Volatility  Standard deviation of last 10 daily returns
                    (how jumpy/risky the stock is)
        RSI         Relative Strength Index (0–100)
                    >70 = overbought (likely to drop)
                    <30 = oversold   (likely to rise)
        BB_upper    Bollinger Band upper line  (SMA_20 + 2×std)
        BB_lower    Bollinger Band lower line  (SMA_20 - 2×std)
    """

    close  = df["Close"]
    high   = df["High"]
    low    = df["Low"]
    volume = df["Volume"]

    # --- Moving averages ---
    df["SMA_10"] = close.rolling(window=10).mean()
    df["SMA_30"] = close.rolling(window=30).mean()
    df["EMA_10"] = close.ewm(span=10, adjust=False).mean()

    # --- Returns (% change) ---
    df["Return_1"] = close.pct_change(1)     # today vs yesterday
    df["Return_5"] = close.pct_change(5)     # today vs 5 days ago

    # --- Volatility ---
    df["Volatility"] = df["Return_1"].rolling(window=10).std()

    # --- RSI (Relative Strength Index) ---
    delta = close.diff()                     # daily price change
    gain  = delta.clip(lower=0)             # keep only positive changes
    loss  = (-delta).clip(lower=0)          # keep only negative changes (positive)
    avg_gain = gain.rolling(window=14).mean()
    avg_loss = loss.rolling(window=14).mean()
    rs        = avg_gain / (avg_loss + 1e-8)  # +1e-8 prevents division by zero
    df["RSI"] = 100 - (100 / (1 + rs))

    # --- Bollinger Bands ---
    sma_20       = close.rolling(window=20).mean()
    std_20       = close.rolling(window=20).std()
    df["BB_upper"] = sma_20 + 2 * std_20
    df["BB_lower"] = sma_20 - 2 * std_20

    # --- Volume normalised (log scale — volume numbers are huge) ---
    df["Volume_log"] = np.log1p(volume)      # log1p(x) = log(x+1), safe for 0

    return df


# -----------------------------------------------------------------------------
# STEP 2b — Process all companies: add indicators, align dates, drop NaNs
# -----------------------------------------------------------------------------

def process_all_companies(raw_data):
    """
    Runs add_technical_indicators() for each company and aligns them so
    all companies share exactly the same set of trading days.

    Returns a dict:  { "AAPL": df_with_features, "MSFT": df_with_features, ... }
    """

    print("STEP 2: Adding technical indicators")
    print("=" * 60)

    processed = {}

    for ticker, df in raw_data.items():
        df = df.copy()
        df = add_technical_indicators(df)

        # Drop rows where any column is NaN
        # (the first ~30 rows will have NaN because rolling windows need history)
        before = len(df)
        df.dropna(inplace=True)
        after  = len(df)

        processed[ticker] = df
        print(f"  {ticker}: {before} days → {after} days after dropping NaN rows")

    # Align all companies to their common trading dates
    # (different stocks might have slightly different holiday calendars)
    common_dates = processed[COMPANIES[0]].index
    for ticker in COMPANIES[1:]:
        common_dates = common_dates.intersection(processed[ticker].index)

    for ticker in COMPANIES:
        processed[ticker] = processed[ticker].loc[common_dates]

    print(f"\n  Common trading days across all companies: {len(common_dates)}")
    print(f"  Date range: {common_dates[0].date()} → {common_dates[-1].date()}")
    print()

    return processed


# -----------------------------------------------------------------------------
# STEP 2c — Decide which columns to use as features (inputs to the model)
# -----------------------------------------------------------------------------

# These are the columns the model will receive as input for each day
FEATURE_COLS = [
    "Close",        # closing price
    "Open",         # opening price
    "High",         # daily high
    "Low",          # daily low
    "Volume_log",   # trading volume (log-scaled)
    "SMA_10",       # 10-day moving average
    "SMA_30",       # 30-day moving average
    "EMA_10",       # exponential moving average
    "Return_1",     # 1-day return
    "Return_5",     # 5-day return
    "Volatility",   # 10-day volatility
    "RSI",          # relative strength index
    "BB_upper",     # Bollinger band upper
    "BB_lower",     # Bollinger band lower
]

# This is what we want the model to predict (the label / target)
TARGET_COL = "Close"


# -----------------------------------------------------------------------------
# STEP 2d — Normalise data (scale all numbers to 0–1 range)
# -----------------------------------------------------------------------------

def normalise_data(processed):
    """
    Machine learning models learn much better when all numbers are on the
    same scale.  A Close price might be $185, but RSI is always 0-100, and
    Return_1 is tiny like 0.002.  Without normalisation, the model pays too
    much attention to big numbers.

    We use MinMaxScaler: it maps the min value in training data → 0
    and the max value → 1.  Everything else lands in between.

    IMPORTANT: We fit the scaler ONLY on training data, then apply it to
    val and test data.  This prevents "data leakage" (cheating by using
    future info during training).

    Returns:
        features_array  shape: (num_days, num_companies, num_features)
        target_array    shape: (num_days, num_companies)
        scalers         dict of fitted scalers (needed to reverse-transform predictions)
        split_indices   (train_end, val_end) index positions
    """

    num_companies  = len(COMPANIES)
    num_days       = len(processed[COMPANIES[0]])
    num_features   = len(FEATURE_COLS)

    # Calculate where to split the data
    train_end = int(num_days * TRAIN_RATIO)
    val_end   = int(num_days * (TRAIN_RATIO + VAL_RATIO))

    print("STEP 2c: Normalising data")
    print("=" * 60)
    print(f"  Total days    : {num_days}")
    print(f"  Train days    : {train_end}  (days 0 → {train_end-1})")
    print(f"  Val days      : {val_end - train_end}  (days {train_end} → {val_end-1})")
    print(f"  Test days     : {num_days - val_end}  (days {val_end} → {num_days-1})")
    print()

    # Build big arrays to hold everything
    # Shape explanation:
    #   features_array[day, company, feature]
    #   e.g. features_array[10, 0, 3] = day 10, AAPL, feature index 3
    features_array = np.zeros((num_days, num_companies, num_features), dtype=np.float32)
    target_array   = np.zeros((num_days, num_companies),               dtype=np.float32)

    scalers = {}   # store one scaler per company so we can invert later

    for c_idx, ticker in enumerate(COMPANIES):
        df = processed[ticker]

        X = df[FEATURE_COLS].values   # shape: (num_days, num_features)
        y = df[TARGET_COL].values     # shape: (num_days,)

        # Fit scaler on training rows only
        scaler = MinMaxScaler(feature_range=(0, 1))
        scaler.fit(X[:train_end])           # learn min/max from training data only

        X_scaled = scaler.transform(X)     # apply to all days

        features_array[:, c_idx, :] = X_scaled

        # IMPORTANT: also scale the target (Close price) to 0-1
        # The model outputs 0-1 values, so the target must also be 0-1.
        # We use the Close column (index 0) from the already-fitted scaler.
        # close_min and close_max come from the training period only.
        close_min = scaler.data_min_[0]   # min Close price seen in training
        close_max = scaler.data_max_[0]   # max Close price seen in training
        y_scaled  = (y - close_min) / (close_max - close_min + 1e-8)
        target_array[:, c_idx] = y_scaled

        scalers[ticker] = scaler
        print(f"  {ticker}: scaled {num_features} features | "
              f"close price range ${y.min():.0f} → ${y.max():.0f} → scaled 0–1")

    print()
    return features_array, target_array, scalers, (train_end, val_end)


# -----------------------------------------------------------------------------
# STEP 2e — Create sliding window sequences
# -----------------------------------------------------------------------------

def create_sequences(features_array, target_array, split_indices):
    """
    Converts the day-by-day arrays into (input_sequence, target) pairs.

    Example with SEQ_LEN=30, PREDICT_LEN=1:

        Input:  days 0–29   → Target: day 30  (Close price for all companies)
        Input:  days 1–30   → Target: day 31
        Input:  days 2–31   → Target: day 32
        ...

    Each input has shape:  (num_companies, SEQ_LEN, num_features)
    Each target has shape: (num_companies,)

    We create separate sequence lists for train, val, and test.
    """

    train_end, val_end = split_indices

    def _make_sequences(start_day, end_day):
        """Helper: creates sequences from day start_day to end_day."""
        X_list, y_list = [], []
        for i in range(start_day, end_day - SEQ_LEN - PREDICT_LEN + 1):
            # Input window: days i to i+SEQ_LEN  (shape: num_companies, SEQ_LEN, features)
            X_seq = features_array[i : i + SEQ_LEN]          # (SEQ_LEN, companies, features)
            X_seq = X_seq.transpose(1, 0, 2)                  # (companies, SEQ_LEN, features)

            # Target: the Close price SEQ_LEN days after the start
            y_seq = target_array[i + SEQ_LEN + PREDICT_LEN - 1]  # (companies,)

            X_list.append(X_seq)
            y_list.append(y_seq)

        return np.array(X_list), np.array(y_list)

    print("STEP 2d: Creating sliding-window sequences")
    print("=" * 60)

    X_train, y_train = _make_sequences(0,         train_end)
    X_val,   y_val   = _make_sequences(train_end, val_end)
    X_test,  y_test  = _make_sequences(val_end,   len(features_array))

    print(f"  Train sequences : {len(X_train)}")
    print(f"  Val   sequences : {len(X_val)}")
    print(f"  Test  sequences : {len(X_test)}")
    print(f"\n  Each input  shape: {X_train[0].shape}  "
          f"= (companies={len(COMPANIES)}, days={SEQ_LEN}, features={len(FEATURE_COLS)})")
    print(f"  Each target shape: {y_train[0].shape}  "
          f"= (companies,) — next-day Close price")
    print()

    return (X_train, y_train), (X_val, y_val), (X_test, y_test)


# -----------------------------------------------------------------------------
# STEP 2f — Save everything so other scripts can load it quickly
# -----------------------------------------------------------------------------

def save_processed_data(X_train, y_train, X_val, y_val, X_test, y_test,
                         scalers, processed, data_dir=DATA_DIR):
    """Saves all prepared data to disk so we don't have to reprocess every run."""

    os.makedirs(data_dir, exist_ok=True)

    np.save(os.path.join(data_dir, "X_train.npy"), X_train)
    np.save(os.path.join(data_dir, "y_train.npy"), y_train)
    np.save(os.path.join(data_dir, "X_val.npy"),   X_val)
    np.save(os.path.join(data_dir, "y_val.npy"),   y_val)
    np.save(os.path.join(data_dir, "X_test.npy"),  X_test)
    np.save(os.path.join(data_dir, "y_test.npy"),  y_test)

    # Save scalers (needed to convert predictions back to real dollar amounts)
    with open(os.path.join(data_dir, "scalers.pkl"), "wb") as f:
        pickle.dump(scalers, f)

    # Save one CSV per company so you can inspect the processed features
    for ticker, df in processed.items():
        df.to_csv(os.path.join(data_dir, f"{ticker}_processed.csv"))

    print("STEP 2e: Saved all processed data to disk")
    print("=" * 60)
    print(f"  Saved to: {os.path.abspath(data_dir)}/")
    print("  Files: X_train.npy, y_train.npy, X_val.npy, y_val.npy,")
    print("         X_test.npy, y_test.npy, scalers.pkl")
    print("         + one *_processed.csv per company")
    print()


def load_processed_data(data_dir=DATA_DIR):
    """Loads previously saved data — call this from model/train scripts."""

    X_train = np.load(os.path.join(data_dir, "X_train.npy"))
    y_train = np.load(os.path.join(data_dir, "y_train.npy"))
    X_val   = np.load(os.path.join(data_dir, "X_val.npy"))
    y_val   = np.load(os.path.join(data_dir, "y_val.npy"))
    X_test  = np.load(os.path.join(data_dir, "X_test.npy"))
    y_test  = np.load(os.path.join(data_dir, "y_test.npy"))

    with open(os.path.join(data_dir, "scalers.pkl"), "rb") as f:
        scalers = pickle.load(f)

    return (X_train, y_train), (X_val, y_val), (X_test, y_test), scalers


# -----------------------------------------------------------------------------
# MAIN — Run this file directly to execute all steps
# -----------------------------------------------------------------------------

if __name__ == "__main__":

    print("\n" + "=" * 60)
    print("  LSTM-GNN Stock Prediction — Data Pipeline")
    print("  Companies:", ", ".join(COMPANIES))
    print("=" * 60 + "\n")

    # --- Step 1: Download ---
    raw_data = download_data()

    # --- Step 2a: Add indicators ---
    processed = process_all_companies(raw_data)

    # --- Step 2b: Peek at what the data looks like ---
    print("Sample: AAPL processed data (last 3 rows):")
    print(processed["AAPL"][FEATURE_COLS].tail(3).to_string())
    print()

    # --- Step 2c: Normalise ---
    features_array, target_array, scalers, split_indices = normalise_data(processed)

    # --- Step 2d: Create sequences ---
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = create_sequences(
        features_array, target_array, split_indices
    )

    # --- Step 2e: Save ---
    save_processed_data(X_train, y_train, X_val, y_val, X_test, y_test,
                        scalers, processed)

    # --- Final summary ---
    print("=" * 60)
    print("  ALL DONE!  Data is ready for the model.")
    print("=" * 60)
    print()
    print("What was created:")
    print(f"  data/X_train.npy  — shape {X_train.shape}")
    print(f"    (sequences, companies, days, features)")
    print(f"  data/y_train.npy  — shape {y_train.shape}")
    print(f"    (sequences, companies)  — next-day Close prices")
    print()
    print("Next step: run  python src/graph.py  to build the company graph")
    print()