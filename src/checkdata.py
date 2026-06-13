# =============================================================================
# check_data.py  —  Run this AFTER data.py to visually verify your data
# =============================================================================
#
# This script loads the processed data and prints/plots things so you can
# confirm everything looks correct before moving to the model.
#
# Run: python check_data.py
# =============================================================================

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import pickle
import os

DATA_DIR  = "data"
COMPANIES = ["AAPL", "MSFT", "JPM", "GS", "JNJ"]

# ---- Load data ---------------------------------------------------------------

print("Loading processed data from disk ...\n")

X_train = np.load(os.path.join(DATA_DIR, "X_train.npy"))
y_train = np.load(os.path.join(DATA_DIR, "y_train.npy"))
X_val   = np.load(os.path.join(DATA_DIR, "X_val.npy"))
y_val   = np.load(os.path.join(DATA_DIR, "y_val.npy"))
X_test  = np.load(os.path.join(DATA_DIR, "X_test.npy"))
y_test  = np.load(os.path.join(DATA_DIR, "y_test.npy"))

with open(os.path.join(DATA_DIR, "scalers.pkl"), "rb") as f:
    scalers = pickle.load(f)

# ---- Print shapes ------------------------------------------------------------

print("=" * 50)
print("DATA SHAPES")
print("=" * 50)
print(f"X_train : {X_train.shape}")
print(f"  meaning: ({X_train.shape[0]} sequences,")
print(f"            {X_train.shape[1]} companies,")
print(f"            {X_train.shape[2]} days per sequence,")
print(f"            {X_train.shape[3]} features per day)")
print()
print(f"y_train : {y_train.shape}")
print(f"  meaning: ({y_train.shape[0]} sequences, {y_train.shape[1]} companies)")
print(f"  → each value = next-day Close price in USD")
print()

# ---- Show one sequence as a table -------------------------------------------

print("=" * 50)
print("EXAMPLE: First training sequence, AAPL (company 0)")
print("         (values are scaled 0–1, not dollar amounts)")
print("=" * 50)
print(f"{'Day':>4} | {'Close':>7} | {'RSI':>7} | {'Return1':>9} | {'Volatil':>9}")
print("-" * 50)
for day in range(5):       # just show first 5 of the 30 days
    row = X_train[0, 0, day]   # sequence 0, company 0 (AAPL), day
    print(f"{day+1:>4} | {row[0]:>7.4f} | {row[11]:>7.4f} | {row[8]:>9.6f} | {row[10]:>9.6f}")
print("  ... (30 days total)")
print()
print(f"Target (next-day Close for all companies): {y_train[0]}")
print()

# ---- Correlation heatmap (from raw CSV) --------------------------------------

import pandas as pd

print("=" * 50)
print("CORRELATION MATRIX between companies")
print("(How much do they move together? 1.0 = perfect)")
print("=" * 50)

# Load raw close prices
closes = {}
for ticker in COMPANIES:
    path = os.path.join(DATA_DIR, f"{ticker}_processed.csv")
    df   = pd.read_csv(path, index_col=0, parse_dates=True)
    closes[ticker] = df["Close"]

close_df = pd.DataFrame(closes)
corr     = close_df.pct_change().corr()   # correlate daily RETURNS not prices

print(corr.round(2).to_string())
print()

# ---- Plot: Close prices for all companies ------------------------------------

fig = plt.figure(figsize=(14, 8))
gs  = gridspec.GridSpec(2, 3, figure=fig)
fig.suptitle("Stock Data Verification — 5 Companies", fontsize=14, y=1.01)

colors = ["#7F77DD", "#1D9E75", "#E8593C", "#BA7517", "#3B8BD4"]

# Top row: raw close prices
ax1 = fig.add_subplot(gs[0, :2])
for i, ticker in enumerate(COMPANIES):
    prices = close_df[ticker]
    ax1.plot(prices.index, prices.values, label=ticker, color=colors[i], linewidth=1.2)
ax1.set_title("Close Prices (2 years)")
ax1.set_ylabel("Price (USD)")
ax1.legend(loc="upper left", fontsize=8)
ax1.grid(alpha=0.3)

# Top right: correlation heatmap
ax2 = fig.add_subplot(gs[0, 2])
im   = ax2.imshow(corr.values, cmap="RdYlGn", vmin=-1, vmax=1)
ax2.set_xticks(range(len(COMPANIES)))
ax2.set_yticks(range(len(COMPANIES)))
ax2.set_xticklabels(COMPANIES, fontsize=8, rotation=45)
ax2.set_yticklabels(COMPANIES, fontsize=8)
for i in range(len(COMPANIES)):
    for j in range(len(COMPANIES)):
        ax2.text(j, i, f"{corr.values[i,j]:.2f}", ha="center", va="center", fontsize=7)
ax2.set_title("Correlation matrix")
plt.colorbar(im, ax=ax2, fraction=0.046)

# Bottom row: normalised features for AAPL
ax3 = fig.add_subplot(gs[1, :])
aapl_seq = X_train[50, 0]   # sequence #50, AAPL — arbitrary choice
feature_names = ["Close", "Open", "High", "Low", "Volume_log",
                 "SMA_10", "SMA_30", "EMA_10", "Return_1", "Return_5",
                 "Volatility", "RSI", "BB_upper", "BB_lower"]
for fi, fname in enumerate(["Close", "SMA_10", "RSI", "Return_1", "Volatility"]):
    idx = feature_names.index(fname)
    ax3.plot(aapl_seq[:, idx], label=fname, linewidth=1.2)
ax3.set_title("AAPL — normalised features (one 30-day sequence, training set)")
ax3.set_xlabel("Day in sequence")
ax3.set_ylabel("Scaled value (0–1)")
ax3.legend(fontsize=8)
ax3.grid(alpha=0.3)

plt.tight_layout()
plot_path = os.path.join(DATA_DIR, "data_check.png")
plt.savefig(plot_path, dpi=120, bbox_inches="tight")
print(f"Plot saved to: {plot_path}")
print("Open that file to see your data visually!")
print()
print("Everything looks good? → Next: run  python src/graph.py")