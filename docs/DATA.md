# Data Acquisition and Preprocessing

## S&P 500 Stock Data Pipeline

This document describes how stock data is acquired, preprocessed, and prepared for the LSTM-GNN model.

## Data Sources

### Primary Data Source
- **yfinance**: Yahoo Finance Python library for downloading historical stock data
- Covers: OHLCV (Open, High, Low, Close, Volume) data
- Frequency: Daily (configurable for intraday)

### S&P 500 Component List
- Source: Wikipedia S&P 500 page or `pandas_datareader`
- 500+ companies with historical membership changes tracked

## Data Fields

### Raw OHLCV Data
| Field | Description |
|-------|-------------|
| Open | Opening price |
| High | Daily high |
| Low | Daily low |
| Close | Closing price (adjusted) |
| Volume | Trading volume |

### Computed Technical Indicators

#### Moving Averages
| Indicator | Description | Formula |
|-----------|-------------|---------|
| SMA_5 | 5-day Simple Moving Average | `mean(close[-5:])` |
| SMA_20 | 20-day Simple Moving Average | `mean(close[-20:])` |
| EMA_12 | 12-day Exponential Moving Average | `exponential weighted mean` |
| EMA_26 | 26-day Exponential Moving Average | `exponential weighted mean` |

#### Momentum Indicators
| Indicator | Description | Formula |
|-----------|-------------|---------|
| MACD | Moving Average Convergence Divergence | `EMA_12 - EMA_26` |
| RSI | Relative Strength Index | `100 - (100 / (1 + RS))` where RS = avg_gain/avg_loss |

#### Volatility Indicators
| Indicator | Description | Formula |
|-----------|-------------|---------|
| BB_Middle | Bollinger Band Middle | `SMA_20` |
| BB_Upper | Bollinger Band Upper | `BB_Middle + 2*std(20)` |
| BB_Lower | Bollinger Band Lower | `BB_Middle - 2*std(20)` |

#### Volume Indicators
| Indicator | Description | Formula |
|-----------|-------------|---------|
| Volume_SMA | 20-day Volume SMA | `mean(volume[-20:])` |
| Return | Daily Return | `close[t] / close[t-1] - 1` |

## Feature Set

Default feature configuration (12 features per stock):

```python
feature_columns = [
    'Close',      # 0 - Primary target feature
    'Volume',     # 1 - Trading activity
    'Return',     # 2 - Daily returns
    'SMA_5',      # 3 - Short-term trend
    'SMA_20',     # 4 - Medium-term trend
    'RSI',        # 5 - Overbought/oversold
    'MACD',       # 6 - Trend momentum
    'BB_Middle',  # 7 - Bollinger middle
]
```

## Data Preprocessing Pipeline

```
┌─────────────────────────────────────────────────────────────────────┐
│                     Data Preprocessing Pipeline                      │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  1. Download raw OHLCV data from Yahoo Finance                     │
│     └── yf.download(tickers, start_date, end_date)                 │
│                                                                     │
│  2. Align timestamps across all stocks                             │
│     └── Find common trading days (remove missing days)              │
│                                                                     │
│  3. Compute technical indicators                                    │
│     └── Add SMA, EMA, MACD, RSI, Bollinger Bands                   │
│                                                                     │
│  4. Handle missing values                                          │
│     └── Forward fill → Backward fill → Zero fill                   │
│                                                                     │
│  5. Extract features                                                │
│     └── Select relevant columns, convert to numpy                  │
│                                                                     │
│  6. Normalize (MinMaxScaler)                                        │
│     └── Fit on training, transform all sets                        │
│                                                                     │
│  7. Create sequences                                                │
│     └── Sliding window: (seq_len) → (seq_len + predict_len)        │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

## Data Shape Transformation

### Raw Download
```
data_dict = {
    'AAPL': DataFrame(index=dates, columns=[Open, High, Low, Close, Volume]),
    'MSFT': DataFrame(index=dates, columns=[Open, High, Low, Close, Volume]),
    ...
}
```

### After prepare_data()
```
data.shape = (num_stocks, num_timesteps, num_features)
           = (500, ~2500, 12)  # 500 stocks, ~10 years of daily data, 12 features
```

### After StockDataset (sequence creation)
```
__getitem__(idx):
    x.shape = (num_stocks, seq_len, features) = (500, 30, 12)
    y.shape = (num_stocks, predict_len)       = (500, 1)
```

## Train/Validation/Test Split

Split is performed **temporally** (no data leakage):

```
┌─────────────────────────────────────────────────────────────────────┐
│  Time ─────────────────────────────────────────────────────────►    │
├─────────────────────────────────────────────────────────────────────┤
│  Train (70%)              │ Val (15%)           │ Test (15%)        │
│  2022-01-01 to 2023-06-01│ 2023-06-01 to 2024-01-01│ 2024-01-01 to 2024-05-01│
└─────────────────────────────────────────────────────────────────────┘
```

**Important**: The correlation graph is built ONLY from training data to prevent data leakage.

## Data Loading Flow

```python
# 1. Download data
data_dict = StockDataLoader.download_data(
    tickers=sp500_tickers,
    start_date='2022-01-01',
    end_date='2024-05-01'
)

# 2. Add technical indicators
data_dict = {ticker: add_technical_indicators(df) for ticker, df in data_dict.items()}

# 3. Prepare array
data, tickers = StockDataLoader.prepare_data(data_dict)

# 4. Split
train_data, val_data, test_data = StockDataLoader.split_data(data)

# 5. Create datasets (with normalization)
train_dataset = StockDataset(train_data, seq_length=30, normalize=True)
val_dataset = StockDataset(val_data, seq_length=30, normalize=False)  # Use train scaler
test_dataset = StockDataset(test_data, seq_length=30, normalize=False)

# 6. Create dataloaders
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
```

## Normalization Strategy

We use **MinMaxScaler** fitted on training data only:

```python
# Fit on training data
scaler = MinMaxScaler()
train_flat = train_data.reshape(-1, train_data.shape[-1])
scaler.fit(train_flat)

# Apply to all sets (transform only, no fit)
train_normalized = scaler.transform(train_flat).reshape(train_data.shape)
val_normalized = scaler.transform(val_data.reshape(-1, val_data.shape[-1])).reshape(val_data.shape)
test_normalized = scaler.transform(test_data.reshape(-1, test_data.shape[-1])).reshape(test_data.shape)
```

**Why normalize only?** Prevents data leakage from validation/test sets into the training process.

## Handling Missing Data

For stocks with incomplete data:

1. **Common dates**: Only use dates where ALL stocks have data
2. **Fill forward**: Use previous day's value for NaN
3. **Fill backward**: Use next day's value if forward fill failed
4. **Final fallback**: Fill remaining NaN with 0

```python
df = df.fillna(method='ffill').fillna(method='bfill')
data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)
```

## S&P 500 Specific Considerations

### Companies with Insufficient Data
- Newly listed companies may not have full historical data
- **Solution**: Filter to companies with >X days of trading history

### Ticker Symbol Changes
- Companies may change tickers (e.g., FB → META)
- **Solution**: Use adjusted tickers from current S&P 500 list

### Stock Splits and Dividends
- yfinance provides adjusted prices automatically
- **Solution**: Use `yf.download(..., auto_adjust=False)` with adjusted close

## Configuration Options

```python
config = {
    'seq_length': 30,        # Input sequence length (trading days)
    'predict_length': 1,      # Prediction horizon
    'train_ratio': 0.7,       # Training set proportion
    'val_ratio': 0.15,        # Validation set proportion
    'batch_size': 32,         # Training batch size
    'start_date': '2022-01-01',
    'end_date': '2024-05-01',
}
```

## Memory Considerations

For 500 stocks × 2500 days × 12 features:
- Raw data: 500 × 2500 × 12 × 8 bytes ≈ 120 MB (float64)
- Normalized: 500 × 2500 × 12 × 4 bytes ≈ 60 MB (float32)
- With batch size 32: Each batch ~32 × 500 × 30 × 12 × 4 bytes ≈ 23 MB

**Total memory for full pipeline**: ~200-300 MB (acceptable for modern machines)

## Future Enhancements

- [ ] Support for intraday minute-level data
- [ ] Alternative data integration (sentiment, macro indicators)
- [ ] Sector-specific feature engineering
- [ ] Dynamic graph updates (time-evolving correlations)
- [ ] Data augmentation techniques