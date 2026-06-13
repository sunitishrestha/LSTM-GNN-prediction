# =============================================================================
# graph.py  —  Step 3: Build the company graph (nodes + edges)
# =============================================================================
#
# WHAT THIS FILE DOES (plain English):
#
#   A graph has two things:
#       NODES  = the companies  (AAPL, MSFT, JPM, GS, JNJ)
#       EDGES  = connections between companies, drawn when their stock
#                prices are highly correlated
#
#   "Correlated" means: when AAPL goes up, MSFT also tends to go up.
#   We measure this with a number from -1 to +1:
#       +1.0  = they always move together  (identical twins)
#        0.0  = no relationship at all
#       -1.0  = they always move opposite  (rare for stocks)
#
#   If correlation > THRESHOLD (e.g. 0.5), we draw an edge.
#   The edge is BIDIRECTIONAL: AAPL→MSFT and MSFT→AAPL both exist.
#   This is how the GNN passes information in both directions.
#
#   Output (what PyTorch Geometric needs):
#       edge_index   shape (2, num_edges)  — which nodes are connected
#       edge_weight  shape (num_edges,)    — how strong each connection is
#
# =============================================================================

import os
import numpy as np
import pandas as pd
import pickle
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# ── configuration ─────────────────────────────────────────────────────────────

COMPANIES = ["AAPL", "MSFT", "JPM", "GS", "JNJ"]

# Index numbers for each company (the GNN refers to companies by number, not name)
COMPANY_INDEX = {ticker: i for i, ticker in enumerate(COMPANIES)}
# Result: {"AAPL": 0, "MSFT": 1, "JPM": 2, "GS": 3, "JNJ": 4}

# Only draw an edge if correlation is above this threshold
CORRELATION_THRESHOLD = 0.3   # you can experiment: 0.3 = more edges, 0.7 = fewer

DATA_DIR = "data"

# ── step 1: load processed close prices ───────────────────────────────────────

def load_close_prices(data_dir=DATA_DIR):
    """
    Loads the processed CSV files (created by data.py) and returns
    a DataFrame of daily Close prices for all companies.

    Shape: (num_days, num_companies)
    """
    closes = {}
    for ticker in COMPANIES:
        path = os.path.join(data_dir, f"{ticker}_processed.csv")
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Missing {path}. Did you run data.py first?\n"
                f"Run: python src/data.py"
            )
        df = pd.read_csv(path, index_col=0, parse_dates=True)
        closes[ticker] = df["Close"]

    close_df = pd.DataFrame(closes)   # columns = company tickers
    print(f"Loaded close prices: {close_df.shape[0]} days × {close_df.shape[1]} companies")
    return close_df


# ── step 2: compute the correlation matrix ────────────────────────────────────

def compute_correlation(close_df, train_ratio=0.70):
    """
    Computes correlation between companies using ONLY the training period.

    WHY ONLY TRAINING DATA?
        If we used the full dataset (including test data), the model would
        indirectly "see" the future during training — called data leakage.
        We fit the graph on training data, then apply it to validation + test.

    Returns a DataFrame of shape (num_companies, num_companies).
    Values range from -1 to +1.
    """
    # Use only training rows
    train_end = int(len(close_df) * train_ratio)
    train_prices = close_df.iloc[:train_end]

    # Convert prices → daily % returns before correlating.
    # WHY RETURNS, NOT PRICES?
    #   Prices drift upward over time (trend), so two random stocks both
    #   growing would show high correlation even if unrelated.
    #   Returns (% change day-to-day) remove that trend.
    returns = train_prices.pct_change().dropna()

    corr_matrix = returns.corr()   # pandas computes all pairs at once

    print("\nCorrelation matrix (training period only):")
    print(corr_matrix.round(2).to_string())
    return corr_matrix


# ── step 3: build edge list from correlation matrix ───────────────────────────

def build_edge_list(corr_matrix, threshold=CORRELATION_THRESHOLD):
    """
    Looks at every pair of companies.
    If their correlation > threshold → draw a bidirectional edge.

    Returns:
        edges        list of (node_i, node_j, weight) tuples
        edge_index   numpy array shape (2, num_edges)
        edge_weight  numpy array shape (num_edges,)

    Example output for AAPL(0)↔MSFT(1) with corr=0.87:
        edges = [(0, 1, 0.87), (1, 0, 0.87), ...]
                  ↑from  ↑to   ↑strength
    """

    edges = []   # will hold (from_node, to_node, weight) tuples

    num_companies = len(COMPANIES)

    print(f"\nBuilding edges (threshold = {threshold}):")
    print("-" * 50)

    for i in range(num_companies):
        for j in range(num_companies):
            if i == j:
                continue   # skip self-loops (a company connected to itself)

            ticker_i = COMPANIES[i]
            ticker_j = COMPANIES[j]
            corr = corr_matrix.loc[ticker_i, ticker_j]

            if corr > threshold:
                edges.append((i, j, float(corr)))
                # Note: we add both (i→j) AND (j→i) separately
                # because we iterate over all ordered pairs.
                # When i=0,j=1 we add 0→1
                # When i=1,j=0 we add 1→0  ← that's the reverse direction
                # So every connection is automatically bidirectional!

    # Print a summary of what edges were created
    seen_pairs = set()
    for (i, j, w) in edges:
        pair = (min(i,j), max(i,j))
        if pair not in seen_pairs:
            seen_pairs.add(pair)
            print(f"  EDGE: {COMPANIES[i]:4s} ↔ {COMPANIES[j]:4s}  "
                  f"correlation = {w:.3f}  ✓ above threshold")

    # Pairs NOT connected
    all_pairs = set()
    for i in range(num_companies):
        for j in range(i+1, num_companies):
            all_pairs.add((i, j))
    skipped = all_pairs - seen_pairs
    for (i, j) in skipped:
        corr = corr_matrix.loc[COMPANIES[i], COMPANIES[j]]
        print(f"  SKIP: {COMPANIES[i]:4s} ↔ {COMPANIES[j]:4s}  "
              f"correlation = {corr:.3f}  ✗ below threshold")

    # Convert list of tuples → numpy arrays that PyTorch Geometric expects
    if len(edges) == 0:
        raise ValueError(
            f"No edges created! Lower the threshold (currently {threshold})."
        )

    from_nodes = np.array([e[0] for e in edges], dtype=np.int64)
    to_nodes   = np.array([e[1] for e in edges], dtype=np.int64)
    weights    = np.array([e[2] for e in edges], dtype=np.float32)

    edge_index  = np.stack([from_nodes, to_nodes], axis=0)  # shape: (2, num_edges)
    edge_weight = weights                                     # shape: (num_edges,)

    print(f"\nTotal directed edges : {len(edges)}")
    print(f"  (each bidirectional connection = 2 directed edges)")
    print(f"edge_index  shape : {edge_index.shape}   "
          f"← [from_nodes ; to_nodes]")
    print(f"edge_weight shape : {edge_weight.shape}  "
          f"← correlation strengths")

    return edges, edge_index, edge_weight


# ── step 4: save the graph ────────────────────────────────────────────────────

def save_graph(edge_index, edge_weight, corr_matrix, data_dir=DATA_DIR):
    """Saves edge_index and edge_weight to disk for use by the model."""

    os.makedirs(data_dir, exist_ok=True)

    np.save(os.path.join(data_dir, "edge_index.npy"),  edge_index)
    np.save(os.path.join(data_dir, "edge_weight.npy"), edge_weight)
    corr_matrix.to_csv(os.path.join(data_dir, "correlation_matrix.csv"))

    print(f"\nSaved to {data_dir}/:")
    print("  edge_index.npy   — which nodes are connected")
    print("  edge_weight.npy  — how strongly")
    print("  correlation_matrix.csv — full matrix for inspection")


def load_graph(data_dir=DATA_DIR):
    """Loads saved graph files. Call this from model/train scripts."""
    edge_index  = np.load(os.path.join(data_dir, "edge_index.npy"))
    edge_weight = np.load(os.path.join(data_dir, "edge_weight.npy"))
    return edge_index, edge_weight


# ── step 5: visualise the graph ───────────────────────────────────────────────

def visualize_graph(edges, corr_matrix, threshold=CORRELATION_THRESHOLD, data_dir=DATA_DIR):
    """
    Draws the graph as a picture:
      - Circles = nodes (companies)
      - Lines   = edges (connections)
      - Line thickness and colour = correlation strength
    """

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle("Company graph — nodes & bidirectional edges", fontsize=14)

    # ── LEFT: the actual graph ──────────────────────────────────────────────
    ax = axes[0]
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(f"Graph (threshold = {threshold})", fontsize=11)

    # Pentagon layout — place 5 nodes evenly around a circle
    num = len(COMPANIES)
    angles = [90 + i * (360 / num) for i in range(num)]   # degrees
    radius = 1.5
    pos = {}   # node positions  {ticker: (x, y)}
    for i, ticker in enumerate(COMPANIES):
        angle_rad = np.deg2rad(angles[i])
        pos[ticker] = (radius * np.cos(angle_rad), radius * np.sin(angle_rad))

    # Draw edges first (so nodes appear on top)
    seen_pairs = set()
    for (i, j, weight) in edges:
        pair = (min(i,j), max(i,j))
        if pair in seen_pairs:
            continue   # draw each undirected edge only once
        seen_pairs.add(pair)

        ti, tj = COMPANIES[i], COMPANIES[j]
        x_vals = [pos[ti][0], pos[tj][0]]
        y_vals = [pos[ti][1], pos[tj][1]]

        # Thickness and colour encode the correlation strength
        lw    = 1 + (weight - threshold) * 8    # thicker = stronger
        alpha = 0.4 + (weight - threshold) * 1.2
        color = "#7F77DD" if weight > 0.75 else "#888780"

        ax.plot(x_vals, y_vals, color=color, linewidth=lw,
                alpha=min(alpha, 0.9), solid_capstyle="round")

        # Label the edge with the correlation value
        mx = (pos[ti][0] + pos[tj][0]) / 2
        my = (pos[ti][1] + pos[tj][1]) / 2
        ax.text(mx, my, f"{weight:.2f}", fontsize=8, ha="center", va="center",
                color=color, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.7))

        # Draw arrowheads on both ends to show bidirectionality
        for (src, dst) in [(ti, tj), (tj, ti)]:
            dx = pos[dst][0] - pos[src][0]
            dy = pos[dst][1] - pos[src][1]
            dist = np.sqrt(dx**2 + dy**2)
            # Arrow tip just outside the destination node circle
            tip_x = pos[dst][0] - dx / dist * 0.28
            tip_y = pos[dst][1] - dy / dist * 0.28
            ax.annotate("", xy=(tip_x, tip_y),
                        xytext=(tip_x - dx/dist*0.001, tip_y - dy/dist*0.001),
                        arrowprops=dict(arrowstyle="-|>", color=color,
                                        lw=0.8, mutation_scale=12))

    # Draw nodes (coloured circles with company names)
    sector_color = {"AAPL": "#EEEDFE", "MSFT": "#EEEDFE",
                    "JPM":  "#E1F5EE", "GS":   "#E1F5EE",
                    "JNJ":  "#FAEEDA"}
    border_color = {"AAPL": "#7F77DD", "MSFT": "#7F77DD",
                    "JPM":  "#1D9E75", "GS":   "#1D9E75",
                    "JNJ":  "#BA7517"}
    text_color   = {"AAPL": "#3C3489", "MSFT": "#3C3489",
                    "JPM":  "#085041", "GS":   "#085041",
                    "JNJ":  "#633806"}

    for ticker, (x, y) in pos.items():
        circle = plt.Circle((x, y), 0.27, color=sector_color[ticker],
                             ec=border_color[ticker], lw=2, zorder=3)
        ax.add_patch(circle)
        ax.text(x, y+0.04, ticker, ha="center", va="center", fontsize=10,
                fontweight="bold", color=text_color[ticker], zorder=4)
        ax.text(x, y-0.09, "node", ha="center", va="center", fontsize=7,
                color=text_color[ticker], zorder=4)

    ax.set_xlim(-2.2, 2.2)
    ax.set_ylim(-2.2, 2.2)

    # Legend
    strong = mpatches.Patch(color="#7F77DD", label="Strong edge (corr > 0.75)")
    medium = mpatches.Patch(color="#888780", label=f"Medium edge (corr {threshold}–0.75)")
    ax.legend(handles=[strong, medium], loc="lower center",
              fontsize=8, framealpha=0.8)

    # ── RIGHT: correlation heatmap ──────────────────────────────────────────
    ax2 = axes[1]
    ax2.set_title("Correlation matrix\n(values used to decide edges)", fontsize=11)
    im = ax2.imshow(corr_matrix.values, cmap="RdYlGn", vmin=0, vmax=1)

    ax2.set_xticks(range(num))
    ax2.set_yticks(range(num))
    ax2.set_xticklabels(COMPANIES, fontsize=9)
    ax2.set_yticklabels(COMPANIES, fontsize=9)

    for i in range(num):
        for j in range(num):
            val = corr_matrix.values[i, j]
            # Put a box around cells that become edges
            if i != j and val > threshold:
                ax2.add_patch(plt.Rectangle((j-0.5, i-0.5), 1, 1,
                              fill=False, edgecolor="#7F77DD", lw=2))
            ax2.text(j, i, f"{val:.2f}", ha="center", va="center",
                     fontsize=9, fontweight="bold" if val > threshold else "normal",
                     color="white" if val < 0.3 else "black")

    plt.colorbar(im, ax=ax2, fraction=0.046)
    ax2.set_xlabel("Purple border = edge created", fontsize=8, color="#7F77DD")

    plt.tight_layout()
    out_path = os.path.join(data_dir, "graph.png")
    plt.savefig(out_path, dpi=130, bbox_inches="tight")
    print(f"\nGraph visualisation saved → {out_path}")
    print("Open that file to see your nodes and edges!")


# ── main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":

    print("\n" + "=" * 60)
    print("  LSTM-GNN — Graph Construction (nodes + edges)")
    print("=" * 60 + "\n")

    # 1. Load close prices
    close_df = load_close_prices()

    # 2. Compute correlation (training data only)
    corr_matrix = compute_correlation(close_df)

    # 3. Build edge list
    edges, edge_index, edge_weight = build_edge_list(corr_matrix)

    # 4. Save
    save_graph(edge_index, edge_weight, corr_matrix)

    # 5. Visualise
    visualize_graph(edges, corr_matrix)

    # 6. Print what the GNN will actually receive
    print("\n" + "=" * 60)
    print("  What the GNN receives (raw arrays):")
    print("=" * 60)
    print("\nedge_index (shape 2 × num_edges):")
    print("  Row 0 = FROM node:  ", edge_index[0])
    print("  Row 1 = TO   node:  ", edge_index[1])
    print("\n  Meaning (decode with COMPANY_INDEX):")
    for k in range(edge_index.shape[1]):
        fr = COMPANIES[edge_index[0, k]]
        to = COMPANIES[edge_index[1, k]]
        w  = edge_weight[k]
        print(f"    edge {k:2d}: {fr} → {to}  (weight {w:.3f})")

    print("\n" + "=" * 60)
    print("  Done! Next: run  python src/model.py")
    print("=" * 60 + "\n")