"""
Advanced Feature Engineering Module
Creates 100+ features for ML models from OHLCV data
"""
import pandas as pd
import numpy as np
from typing import Tuple
import logging
from config import *

logging.basicConfig(level=LOG_LEVEL, format=LOG_FORMAT)
logger = logging.getLogger(__name__)

class FeatureEngineer:
    """Advanced feature engineering for financial data"""
    
    def __init__(self):
        self.indicators = INDICATORS
    
    def create_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create comprehensive feature set
        Returns DF with 100+ features
        """
        df = df.copy()
        df = df.dropna()
        
        # Price-based features
        df = self._create_price_features(df)
        
        # Volatility features
        df = self._create_volatility_features(df)
        
        # Momentum features
        df = self._create_momentum_features(df)
        
        # Trend features
        df = self._create_trend_features(df)
        
        # Volume features
        df = self._create_volume_features(df)
        
        # Microstructure features
        df = self._create_microstructure_features(df)
        
        # Mean reversion features
        df = self._create_mean_reversion_features(df)
        
        # Ensemble features (combinations)
        df = self._create_ensemble_features(df)
        
        # Drop NaN rows created by feature engineering
        df = df.dropna()
        
        logger.info(f"Created {len(df.columns)} features")
        return df
    
    def _create_price_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Price-based features"""
        df['returns'] = df['close'].pct_change()
        df['log_returns'] = np.log(df['close'] / df['close'].shift(1))
        
        # Rate of change
        for period in [5, 10, 20, 50, 200]:
            df[f'roc_{period}'] = df['close'].pct_change(period)
            df[f'log_roc_{period}'] = np.log(df['close'] / df['close'].shift(period))
        
        # Moving averages
        for period in [5, 10, 20, 50, 100, 200]:
            df[f'sma_{period}'] = df['close'].rolling(window=period).mean()
            df[f'ema_{period}'] = df['close'].ewm(span=period, adjust=False).mean()
        
        # Price position relative to MA
        df['price_above_sma20'] = (df['close'] > df['sma_20']).astype(int)
        df['price_above_sma50'] = (df['close'] > df['sma_50']).astype(int)
        
        # Distance to moving averages
        df['dist_sma20'] = (df['close'] - df['sma_20']) / df['sma_20']
        df['dist_ema50'] = (df['close'] - df['ema_50']) / df['ema_50']
        
        return df
    
    def _create_volatility_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Volatility features"""
        # Historical volatility
        for period in [10, 20, 50]:
            df[f'volatility_{period}'] = df['returns'].rolling(window=period).std()
            df[f'volatility_log_{period}'] = df['log_returns'].rolling(window=period).std()
        
        # Parkinson volatility (using high-low)
        df['parkinson_vol'] = np.sqrt(
            np.log(df['high'] / df['low']).rolling(window=20).mean() / (4 * np.log(2))
        )
        
        # Garman-Klass volatility
        df['garman_klass_vol'] = np.sqrt(
            0.5 * np.log(df['high'] / df['low']).rolling(window=20).mean() ** 2 -
            (2 * np.log(2) - 1) * np.log(df['close'] / df['open']).rolling(window=20).mean() ** 2
        )
        
        # Bollinger Bands
        for period in [20, 50]:
            df[f'bb_mid_{period}'] = df['close'].rolling(window=period).mean()
            df[f'bb_std_{period}'] = df['close'].rolling(window=period).std()
            df[f'bb_upper_{period}'] = df[f'bb_mid_{period}'] + (df[f'bb_std_{period}'] * 2)
            df[f'bb_lower_{period}'] = df[f'bb_mid_{period}'] - (df[f'bb_std_{period}'] * 2)
            df[f'bb_width_{period}'] = (df[f'bb_upper_{period}'] - df[f'bb_lower_{period}']) / df[f'bb_mid_{period}']
            df[f'bb_position_{period}'] = (df['close'] - df[f'bb_lower_{period}']) / (df[f'bb_upper_{period}'] - df[f'bb_lower_{period}'])
        
        # ATR (Average True Range)
        df['tr'] = np.maximum(
            df['high'] - df['low'],
            np.maximum(
                np.abs(df['high'] - df['close'].shift()),
                np.abs(df['low'] - df['close'].shift())
            )
        )
        df['atr_14'] = df['tr'].rolling(window=14).mean()
        
        return df
    
    def _create_momentum_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Momentum features"""
        # RSI (Relative Strength Index)
        for period in [7, 14, 21]:
            df[f'rsi_{period}'] = self._calculate_rsi(df['close'], period)
        
        # MACD
        exp1 = df['close'].ewm(span=12, adjust=False).mean()
        exp2 = df['close'].ewm(span=26, adjust=False).mean()
        df['macd'] = exp1 - exp2
        df['macd_signal'] = df['macd'].ewm(span=9, adjust=False).mean()
        df['macd_hist'] = df['macd'] - df['macd_signal']
        
        # Stochastic
        df['stoch_k'], df['stoch_d'] = self._calculate_stochastic(df, 14)
        
        # Momentum
        for period in [10, 20]:
            df[f'momentum_{period}'] = df['close'] - df['close'].shift(period)
        
        # CCI (Commodity Channel Index)
        df['cci'] = self._calculate_cci(df, 20)
        
        return df
    
    def _create_trend_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Trend features"""
        # ADX (Average Directional Index)
        df['adx'] = self._calculate_adx(df, 14)
        
        # Supertrend
        hl2 = (df['high'] + df['low']) / 2
        df['supertrend_basic'] = hl2 + 1 * df['atr_14']
        df['supertrend_lower'] = hl2 - 1 * df['atr_14']
        
        # Linear regression slope
        for period in [20, 50]:
            df[f'lr_slope_{period}'] = self._calculate_lr_slope(df['close'], period)
        
        # Trend strength
        df['trend_strength'] = abs(df['sma_20'] - df['sma_50']) / df['sma_50']
        
        return df
    
    def _create_volume_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Volume features"""
        # OBV (On Balance Volume)
        df['obv'] = (np.sign(df['close'].diff()) * df['volume']).fillna(0).cumsum()
        
        # Volume Moving Averages
        for period in [5, 20]:
            df[f'volume_ma_{period}'] = df['volume'].rolling(window=period).mean()
            df[f'volume_ratio_{period}'] = df['volume'] / df[f'volume_ma_{period}']
        
        # Volume Price Trend
        df['vpt'] = (df['volume'] * df['close'].pct_change()).cumsum()
        
        # VWAP (Volume Weighted Average Price)
        df['vwap'] = (df['volume'] * (df['high'] + df['low'] + df['close']) / 3).rolling(20).sum() / df['volume'].rolling(20).sum()
        
        # Money Flow Index
        df['mfi'] = self._calculate_mfi(df, 14)
        
        return df
    
    def _create_microstructure_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Market microstructure features"""
        # High-Low range
        df['hl_range'] = (df['high'] - df['low']) / df['open']
        
        # Close-Open range
        df['co_range'] = (df['close'] - df['open']) / df['open']
        
        # Close position
        df['close_position'] = (df['close'] - df['low']) / (df['high'] - df['low'])
        
        # Intraday momentum
        df['intraday_momentum'] = (df['close'] - df['open']) / df['open']
        
        # Gap
        df['gap'] = (df['open'] - df['close'].shift(1)) / df['close'].shift(1)
        
        return df
    
    def _create_mean_reversion_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Mean reversion features"""
        # Z-score
        for period in [20, 50]:
            mean = df['close'].rolling(window=period).mean()
            std = df['close'].rolling(window=period).std()
            df[f'zscore_{period}'] = (df['close'] - mean) / std
        
        # Deviation from MA
        df['deviation_sma20'] = df['close'] / df['sma_20'] - 1
        df['deviation_sma50'] = df['close'] / df['sma_50'] - 1
        
        return df
    
    def _create_ensemble_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Ensemble/combination features"""
        # RSI + BB interaction
        if 'rsi_14' in df.columns:
            df['rsi_bb_interact'] = df['rsi_14'] * df.get('bb_position_20', 0)
        
        # MACD + ADX
        if 'macd' in df.columns and 'adx' in df.columns:
            df['macd_adx_score'] = df['macd'] * (df['adx'] / 100.0)
        
        # Volatility regime shifts
        if 'volatility_20' in df.columns:
            df['vol_regime'] = pd.cut(df['volatility_20'], bins=3, labels=['low', 'mid', 'high'])
            df['vol_regime'] = pd.factorize(df['vol_regime'])[0]
        
        return df
    
    # ============ HELPER FUNCTIONS ============
    
    @staticmethod
    def _calculate_rsi(prices, period=14):
        """Calculate RSI"""
        delta = prices.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        return rsi
    
    @staticmethod
    def _calculate_stochastic(df, period=14):
        """Calculate Stochastic oscillator"""
        low_min = df['low'].rolling(window=period).min()
        high_max = df['high'].rolling(window=period).max()
        k = 100 * (df['close'] - low_min) / (high_max - low_min)
        d = k.rolling(window=3).mean()
        return k, d
    
    @staticmethod
    def _calculate_cci(df, period=20):
        """Calculate Commodity Channel Index"""
        tp = (df['high'] + df['low'] + df['close']) / 3
        sma = tp.rolling(window=period).mean()
        mad = tp.rolling(window=period).apply(lambda x: np.mean(np.abs(x - x.mean())))
        cci = (tp - sma) / (0.015 * mad)
        return cci
    
    @staticmethod
    def _calculate_adx(df, period=14):
        """Calculate ADX"""
        high_diff = df['high'].diff()
        low_diff = -df['low'].diff()
        
        plus_dm = np.where((high_diff > low_diff) & (high_diff > 0), high_diff, 0)
        minus_dm = np.where((low_diff > high_diff) & (low_diff > 0), low_diff, 0)
        
        tr = np.maximum(
            df['high'] - df['low'],
            np.maximum(
                np.abs(df['high'] - df['close'].shift()),
                np.abs(df['low'] - df['close'].shift())
            )
        )
        
        atr = pd.Series(tr).rolling(window=period).mean()
        plus_di = 100 * (pd.Series(plus_dm).rolling(window=period).mean() / atr)
        minus_di = 100 * (pd.Series(minus_dm).rolling(window=period).mean() / atr)
        
        di_diff = np.abs(plus_di - minus_di)
        di_sum = plus_di + minus_di
        adx = di_diff / di_sum
        adx = adx.rolling(window=period).mean() * 100
        
        return adx
    
    @staticmethod
    def _calculate_lr_slope(prices, period):
        """Calculate linear regression slope"""
        def slope(x):
            if len(x) < period:
                return np.nan
            x_vals = np.arange(len(x))
            coeffs = np.polyfit(x_vals, x, 1)
            return coeffs[0]
        
        return prices.rolling(window=period).apply(slope, raw=False)
    
    @staticmethod
    def _calculate_mfi(df, period=14):
        """Calculate Money Flow Index"""
        tp = (df['high'] + df['low'] + df['close']) / 3
        mf = tp * df['volume']
        
        positive_mf = mf.where(tp > tp.shift(1), 0)
        negative_mf = mf.where(tp < tp.shift(1), 0)
        
        positive_mf_sum = positive_mf.rolling(window=period).sum()
        negative_mf_sum = negative_mf.rolling(window=period).sum()
        
        mfi = 100 - (100 / (1 + positive_mf_sum / negative_mf_sum))
        return mfi
