"""
Data loading and preprocessing for S&P 500 stock prediction.
Handles S&P 500 ticker list, data downloading, technical indicators,
and sequence creation for LSTM-GNN model.
"""
import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.preprocessing import StandardScaler, MinMaxScaler
import torch
from torch.utils.data import Dataset, DataLoader
from datetime import datetime, timedelta
import warnings
import os
import json

warnings.filterwarnings('ignore')


# S&P 500 Sector Classification
SECTOR_MAPPING = {
    # Information Technology
    'AAPL': 'Technology', 'MSFT': 'Technology', 'GOOGL': 'Technology', 'GOOG': 'Technology',
    'NVDA': 'Technology', 'META': 'Technology', 'AVGO': 'Technology', 'CSCO': 'Technology',
    'ADBE': 'Technology', 'ACN': 'Technology', 'ORCL': 'Technology', 'IBM': 'Technology',
    'INTC': 'Technology', 'AMD': 'Technology', 'QCOM': 'Technology', 'TXN': 'Technology',
    'NOW': 'Technology', 'INTU': 'Technology', 'AMAT': 'Technology', 'KLAC': 'Technology',
    'LRCX': 'Technology', 'MU': 'Technology', 'SNPS': 'Technology', 'CDNS': 'Technology',
    'PANW': 'Technology', 'CRWD': 'Technology', 'FTNT': 'Technology',

    # Healthcare
    'JNJ': 'Healthcare', 'UNH': 'Healthcare', 'PFE': 'Healthcare', 'ABBV': 'Healthcare',
    'MRK': 'Healthcare', 'TMO': 'Healthcare', 'LLY': 'Healthcare', 'BMY': 'Healthcare',
    'AMGN': 'Healthcare', 'GILD': 'Healthcare', 'CVS': 'Healthcare', 'ISRG': 'Healthcare',
    'MDT': 'Healthcare', 'ABT': 'Healthcare', 'SYK': 'Healthcare', 'ZTS': 'Healthcare',
    'REGN': 'Healthcare', 'VRTX': 'Healthcare', 'BIIB': 'Healthcare', 'MRNA': 'Healthcare',

    # Financials
    'JPM': 'Financials', 'BAC': 'Financials', 'WFC': 'Financials', 'GS': 'Financials',
    'MS': 'Financials', 'C': 'Financials', 'BLK': 'Financials', 'SCHW': 'Financials',
    'AXP': 'Financials', 'USB': 'Financials', 'PNC': 'Financials', 'TFC': 'Financials',
    'COF': 'Financials', 'MET': 'Financials', 'PRU': 'Financials', 'AON': 'Financials',
    'MMC': 'Financials', 'CB': 'Financials', 'AFL': 'Financials', 'TRV': 'Financials',

    # Consumer Discretionary
    'AMZN': 'Consumer Discretionary', 'TSLA': 'Consumer Discretionary', 'HD': 'Consumer Discretionary',
    'MCD': 'Consumer Discretionary', 'NKE': 'Consumer Discretionary', 'LOW': 'Consumer Discretionary',
    'SBUX': 'Consumer Discretionary', 'TJX': 'Consumer Discretionary', 'BKNG': 'Consumer Discretionary',
    'MAR': 'Consumer Discretionary', 'CMG': 'Consumer Discretionary', 'GM': 'Consumer Discretionary',
    'F': 'Consumer Discretionary', 'ROST': 'Consumer Discretionary', 'DHI': 'Consumer Discretionary',
    'LEN': 'Consumer Discretionary', 'EXPE': 'Consumer Discretionary', 'EBAY': 'Consumer Discretionary',

    # Communication Services
    'NFLX': 'Communication Services', 'DIS': 'Communication Services', 'T': 'Communication Services',
    'VZ': 'Communication Services', 'CMCSA': 'Communication Services', 'EA': 'Communication Services',
    'ATVI': 'Communication Services', 'TTWO': 'Communication Services', 'LYV': 'Communication Services',

    # Consumer Staples
    'PG': 'Consumer Staples', 'KO': 'Consumer Staples', 'PEP': 'Consumer Staples', 'WMT': 'Consumer Staples',
    'COST': 'Consumer Staples', 'PM': 'Consumer Staples', 'MO': 'Consumer Staples', 'MDLZ': 'Consumer Staples',
    'CL': 'Consumer Staples', 'KMB': 'Consumer Staples', 'GIS': 'Consumer Staples', 'K': 'Consumer Staples',
    'HSY': 'Consumer Staples', 'KHC': 'Consumer Staples', 'SYY': 'Consumer Staples',

    # Energy
    'XOM': 'Energy', 'CVX': 'Energy', 'COP': 'Energy', 'SLB': 'Energy', 'EOG': 'Energy',
    'MPC': 'Energy', 'PSX': 'Energy', 'VLO': 'Energy', 'OXY': 'Energy', 'WMB': 'Energy',
    'KMI': 'Energy', 'HAL': 'Energy', 'BKR': 'Energy', 'DVN': 'Energy', 'FANG': 'Energy',

    # Industrials
    'CAT': 'Industrials', 'BA': 'Industrials', 'GE': 'Industrials', 'HON': 'Industrials',
    'UPS': 'Industrials', 'RTX': 'Industrials', 'LMT': 'Industrials', 'DE': 'Industrials',
    'MMM': 'Industrials', 'FDX': 'Industrials', 'ETN': 'Industrials', 'EMR': 'Industrials',
    'ITW': 'Industrials', 'WM': 'Industrials', 'RSG': 'Industrials', 'NSC': 'Industrials',
    'CSX': 'Industrials', 'ODFL': 'Industrials', 'PH': 'Industrials', 'ROK': 'Industrials',

    # Materials
    'LIN': 'Materials', 'APD': 'Materials', 'SHW': 'Materials', 'ECL': 'Materials',
    'NEM': 'Materials', 'FCX': 'Materials', 'NUE': 'Materials', 'DOW': 'Materials',
    'DD': 'Materials', 'PPG': 'Materials', 'ALB': 'Materials', 'VMC': 'Materials',
    'MLM': 'Materials', 'CF': 'Materials', 'MOS': 'Materials', 'FMC': 'Materials',

    # Real Estate
    'PLD': 'Real Estate', 'AMT': 'Real Estate', 'PLD': 'Real Estate', 'CCI': 'Real Estate',
    'EQIX': 'Real Estate', 'PSA': 'Real Estate', 'SPG': 'Real Estate', 'O': 'Real Estate',
    'DLR': 'Real Estate', 'MAA': 'Real Estate', 'WELL': 'Real Estate', 'CBRE': 'Real Estate',

    # Utilities
    'NEE': 'Utilities', 'DUK': 'Utilities', 'SO': 'Utilities', 'D': 'Utilities',
    'AEP': 'Utilities', 'SRE': 'Utilities', 'EXC': 'Utilities', 'XEL': 'Utilities',
    'ED': 'Utilities', 'PEG': 'Utilities', 'ETR': 'Utilities', 'EIX': 'Utilities',
}


def get_default_tickers():
    """Return default list of S&P 500 tickers for the model."""
    return list(SECTOR_MAPPING.keys())


class StockDataset(Dataset):
    """PyTorch dataset for stock price prediction with sliding window."""

    def __init__(self, data, seq_length=30, predict_length=1, normalize=True, scaler=None):
        """
        Args:
            data: (num_stocks, num_timesteps, num_features) stock data
            seq_length: Number of timesteps to use as input
            predict_length: Number of timesteps to predict
            normalize: Whether to normalize data
            scaler: Pre-fitted scaler (if normalize=True and scaler provided)
        """
        self.data = data
        self.seq_length = seq_length
        self.predict_length = predict_length
        self.num_stocks = data.shape[0]
        self.num_timesteps = data.shape[1]

        if normalize:
            if scaler is None:
                self.scaler = MinMaxScaler()
                # Flatten to (num_stocks * num_timesteps, num_features)
                reshaped = data.reshape(-1, data.shape[-1])
                self.scaler.fit(reshaped)
            else:
                self.scaler = scaler

            # Transform
            reshaped = data.reshape(-1, data.shape[-1])
            self.data = self.scaler.transform(reshaped)
            self.data = self.data.reshape(self.num_stocks, self.num_timesteps, -1)
        else:
            self.scaler = None

    def __len__(self):
        return max(0, self.num_timesteps - self.seq_length - self.predict_length + 1)

    def __getitem__(self, idx):
        # Input sequence: all stocks at time idx to idx+seq_length-1
        x = self.data[:, idx:idx + self.seq_length, :]  # (num_stocks, seq_len, features)

        # Target: all stocks at time idx+seq_length (next time step)
        y = self.data[:, idx + self.seq_length:idx + self.seq_length + self.predict_length, 0]  # (num_stocks, predict_len)

        return torch.FloatTensor(x), torch.FloatTensor(y)


class StockDataLoader:
    """Data loading and preprocessing for S&P 500 stock data."""

    @staticmethod
    def get_sp500_tickers():
        """Get list of S&P 500 tickers."""
        return get_default_tickers()

    @staticmethod
    def download_data(tickers, start_date, end_date, progress=True):
        """
        Download historical stock data from Yahoo Finance.

        Args:
            tickers: List of stock tickers
            start_date: Start date (YYYY-MM-DD)
            end_date: End date (YYYY-MM-DD)
            progress: Show progress bar

        Returns:
            data_dict: Dictionary with ticker as key and DataFrame as value
        """
        data_dict = {}
        tickers_to_fetch = [t for t in tickers if t in SECTOR_MAPPING]

        print(f"Downloading data for {len(tickers_to_fetch)} stocks...")

        for i, ticker in enumerate(tickers_to_fetch):
            if progress:
                print(f"[{i+1}/{len(tickers_to_fetch)}] Downloading {ticker}...", end=' ')

            try:
                df = yf.download(ticker, start=start_date, end=end_date, progress=False)
                if len(df) > 100:  # Require at least 100 days of data
                    data_dict[ticker] = df
                    if progress:
                        print(f"✓ {len(df)} records")
                else:
                    if progress:
                        print(f"✗ Insufficient data ({len(df)} records)")
            except Exception as e:
                if progress:
                    print(f"✗ Error: {str(e)[:50]}")

        print(f"\nSuccessfully downloaded {len(data_dict)} stocks")
        return data_dict

    @staticmethod
    def add_technical_indicators(df):
        """
        Add technical indicators to stock DataFrame.

        Args:
            df: DataFrame with OHLCV data (must have Close and Volume columns)

        Returns:
            df: DataFrame with additional technical indicator columns
        """
        if df is None or len(df) < 50:
            return df

        close = df['Close'].squeeze() if isinstance(df['Close'], pd.DataFrame) else df['Close']
        volume = df['Volume'].squeeze() if isinstance(df['Volume'], pd.DataFrame) else df['Volume']

        # Simple Moving Averages
        df['SMA_5'] = close.rolling(window=5, min_periods=1).mean()
        df['SMA_20'] = close.rolling(window=20, min_periods=1).mean()
        df['SMA_50'] = close.rolling(window=50, min_periods=1).mean()

        # Exponential Moving Averages
        df['EMA_12'] = close.ewm(span=12, adjust=False).mean()
        df['EMA_26'] = close.ewm(span=26, adjust=False).mean()

        # MACD
        df['MACD'] = df['EMA_12'] - df['EMA_26']
        df['MACD_Signal'] = df['MACD'].ewm(span=9, adjust=False).mean()

        # RSI (Relative Strength Index)
        delta = close.diff()
        gain = delta.where(delta > 0, 0).rolling(window=14, min_periods=1).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14, min_periods=1).mean()
        rs = gain / (loss + 1e-10)
        df['RSI'] = 100 - (100 / (1 + rs))

        # Bollinger Bands
        df['BB_Middle'] = close.rolling(window=20, min_periods=1).mean()
        bb_std = close.rolling(window=20, min_periods=1).std()
        df['BB_Upper'] = df['BB_Middle'] + (bb_std * 2)
        df['BB_Lower'] = df['BB_Middle'] - (bb_std * 2)
        df['BB_Width'] = (df['BB_Upper'] - df['BB_Lower']) / (df['BB_Middle'] + 1e-10)

        # Volume indicators
        df['Volume_SMA_20'] = volume.rolling(window=20, min_periods=1).mean()
        df['Volume_Ratio'] = volume / (df['Volume_SMA_20'] + 1e-10)

        # Price change indicators
        df['Return_1d'] = close.pct_change()
        df['Return_5d'] = close.pct_change(5)
        df['Return_20d'] = close.pct_change(20)

        # High-Low range
        high = df['High'].squeeze() if isinstance(df['High'], pd.DataFrame) else df['High']
        low = df['Low'].squeeze() if isinstance(df['Low'], pd.DataFrame) else df['Low']
        df['HL_Range'] = (high - low) / (close + 1e-10)

        # Average True Range (simplified)
        df['ATR'] = df['HL_Range'].rolling(window=14, min_periods=1).mean() * close

        return df

    @staticmethod
    def prepare_data(data_dict, feature_columns=None, min_common_dates=500):
        """
        Prepare data for model training by aligning timestamps.

        Args:
            data_dict: Dictionary with ticker and DataFrame
            feature_columns: List of columns to use as features
            min_common_dates: Minimum number of common dates required

        Returns:
            data: (num_stocks, num_timesteps, num_features) array
            tickers: List of tickers in order
            dates: List of common dates
        """
        if feature_columns is None:
            feature_columns = [
                'Close', 'Volume', 'Return_1d', 'SMA_5', 'SMA_20',
                'RSI', 'MACD', 'BB_Middle', 'BB_Width', 'Volume_Ratio',
                'Return_5d', 'HL_Range'
            ]

        # Find common dates across all downloaded stocks
        all_dates = None
        valid_tickers = []

        for ticker, df in data_dict.items():
            if df is not None and len(df) > 100:
                df_dates = set(df.index)
                if all_dates is None:
                    all_dates = df_dates
                else:
                    all_dates = all_dates.intersection(df_dates)
                valid_tickers.append(ticker)

        if all_dates is None or len(all_dates) < min_common_dates:
            print(f"Warning: Only {len(all_dates) if all_dates else 0} common dates found")
            return None, [], []

        common_dates = sorted(list(all_dates))
        print(f"Using {len(common_dates)} common trading dates for {len(valid_tickers)} stocks")

        # Sort tickers for consistency
        tickers = sorted(valid_tickers)
        num_stocks = len(tickers)
        num_timesteps = len(common_dates)
        num_features = len(feature_columns)

        # Create data array
        data = np.zeros((num_stocks, num_timesteps, num_features))

        for i, ticker in enumerate(tickers):
            df = data_dict[ticker].loc[common_dates]

            # Fill missing values
            df = df.ffill().bfill()

            # Extract features
            for j, col in enumerate(feature_columns):
                if col in df.columns:
                    data[i, :, j] = df[col].values
                else:
                    # Compute from close if column missing
                    if col == 'Return_1d':
                        data[i, :, j] = df['Close'].pct_change().fillna(0).values
                    else:
                        data[i, :, j] = 0

        # Final cleanup: replace any remaining NaN/inf
        data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)

        return data, tickers, common_dates

    @staticmethod
    def split_data(data, train_ratio=0.7, val_ratio=0.15):
        """
        Split data into train, validation, and test sets temporally.

        Args:
            data: (num_stocks, num_timesteps, num_features) array
            train_ratio: Fraction for training
            val_ratio: Fraction for validation

        Returns:
            train_data, val_data, test_data
        """
        num_timesteps = data.shape[1]

        train_end = int(num_timesteps * train_ratio)
        val_end = train_end + int(num_timesteps * val_ratio)

        train_data = data[:, :train_end, :].copy()
        val_data = data[:, train_end:val_end, :].copy()
        test_data = data[:, val_end:, :].copy()

        print(f"\nData split:")
        print(f"  Train:   {train_data.shape[1]} timesteps ({train_data.shape[1]/num_timesteps*100:.1f}%)")
        print(f"  Val:     {val_data.shape[1]} timesteps ({val_data.shape[1]/num_timesteps*100:.1f}%)")
        print(f"  Test:    {test_data.shape[1]} timesteps ({test_data.shape[1]/num_timesteps*100:.1f}%)")

        return train_data, val_data, test_data

    @staticmethod
    def create_dataloaders(train_data, val_data, test_data, seq_length, batch_size, scaler=None):
        """
        Create PyTorch DataLoaders for training, validation, and test sets.

        Args:
            train_data: Training data
            val_data: Validation data
            test_data: Test data
            seq_length: Sequence length for sliding window
            batch_size: Batch size for DataLoaders
            scaler: Pre-fitted scaler (for validation/test normalization)

        Returns:
            train_loader, val_loader, test_loader, scaler
        """
        # Create datasets (normalize training, use scaler for val/test)
        train_dataset = StockDataset(
            train_data, seq_length=seq_length, normalize=True, scaler=None
        )

        val_dataset = StockDataset(
            val_data, seq_length=seq_length, normalize=False, scaler=train_dataset.scaler
        )

        test_dataset = StockDataset(
            test_data, seq_length=seq_length, normalize=False, scaler=train_dataset.scaler
        )

        # Create dataloaders
        train_loader = DataLoader(
            train_dataset, batch_size=batch_size, shuffle=True, num_workers=0
        )
        val_loader = DataLoader(
            val_dataset, batch_size=batch_size, shuffle=False, num_workers=0
        )
        test_loader = DataLoader(
            test_dataset, batch_size=batch_size, shuffle=False, num_workers=0
        )

        return train_loader, val_loader, test_loader, train_dataset.scaler


def save_data(data, tickers, filepath):
    """Save processed data to disk."""
    np.save(filepath, data)
    with open(filepath.replace('.npy', '_tickers.json'), 'w') as f:
        json.dump(tickers, f)


def load_data(filepath):
    """Load processed data from disk."""
    data = np.load(filepath)
    with open(filepath.replace('.npy', '_tickers.json'), 'r') as f:
        tickers = json.load(f)
    return data, tickers