"""
Advanced Data Fetching Module
Uses free APIs: yfinance, Alpha Vantage, and CCXT for crypto/forex
"""
import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import logging
from typing import Dict, List, Tuple
import requests
from config import *

logging.basicConfig(level=LOG_LEVEL, format=LOG_FORMAT)
logger = logging.getLogger(__name__)

class DataFetcher:
    """Fetch market data from multiple free sources"""
    
    def __init__(self):
        self.data_cache = {}
        self.symbols = SYMBOLS
        
    def fetch_ohlcv(self, symbol: str, interval: str = "1d", 
                   start_date: str = None, end_date: str = None) -> pd.DataFrame:
        """
        Fetch OHLCV data using yfinance (unlimited free access)
        
        Args:
            symbol: Stock symbol (e.g., 'AAPL')
            interval: '1d' for daily, '1h' for hourly, '15m' for 15-minute
            start_date: Start date (YYYY-MM-DD)
            end_date: End date (YYYY-MM-DD)
        
        Returns:
            DataFrame with OHLCV data
        """
        try:
            if start_date is None:
                start_date = (datetime.now() - timedelta(days=730)).strftime('%Y-%m-%d')
            if end_date is None:
                end_date = datetime.now().strftime('%Y-%m-%d')
            
            logger.info(f"Fetching {symbol} data from {start_date} to {end_date}")
            
            data = yf.download(
                symbol, 
                start=start_date, 
                end=end_date, 
                interval=interval,
                progress=False
            )
            
            # Ensure column names are lowercase
            data.columns = [col.lower() for col in data.columns]
            
            # Handle single symbol index issue
            if len(data) == 0:
                logger.warning(f"No data fetched for {symbol}")
                return pd.DataFrame()
            
            data['symbol'] = symbol
            self.data_cache[symbol] = data
            
            logger.info(f"Successfully fetched {len(data)} rows for {symbol}")
            return data
            
        except Exception as e:
            logger.error(f"Error fetching data for {symbol}: {str(e)}")
            return pd.DataFrame()
    
    def fetch_multiple(self, symbols: List[str] = None, interval: str = "1d",
                      start_date: str = None, end_date: str = None) -> Dict[str, pd.DataFrame]:
        """Fetch data for multiple symbols"""
        if symbols is None:
            symbols = self.symbols
        
        data = {}
        for symbol in symbols:
            data[symbol] = self.fetch_ohlcv(symbol, interval, start_date, end_date)
        
        return data
    
    def fetch_intraday_data(self, symbol: str) -> pd.DataFrame:
        """Fetch intraday data (15-min intervals) for same-day analysis"""
        return self.fetch_ohlcv(symbol, interval="15m", 
                               start_date=datetime.now().strftime('%Y-%m-%d'))
    
    def fetch_macro_indicators(self) -> pd.DataFrame:
        """
        Fetch macro indicators: VIX, DXY, Bonds
        Free sources: Yahoo Finance, FRED (Federal Reserve Economic Data)
        """
        macro_symbols = ["^VIX", "^DXY", "^TNX", "^TYX"]  # VIX, USD Index, 10Y, 30Y
        macro_data = {}
        
        for symbol in macro_symbols:
            try:
                data = yf.download(symbol, period="1y", progress=False)
                if not data.empty:
                    macro_data[symbol] = data['Adj Close']
            except:
                pass
        
        return pd.DataFrame(macro_data) if macro_data else pd.DataFrame()
    
    def fetch_sentiment_data(self, symbol: str) -> Dict:
        """
        Fetch sentiment data from free sources
        Using NewsAPI free tier or finviz
        """
        sentiment = {
            "reddit": self._fetch_reddit_sentiment(symbol),
            "twitter": self._fetch_twitter_sentiment(symbol),
            "news": self._fetch_news_sentiment(symbol)
        }
        return sentiment
    
    def _fetch_reddit_sentiment(self, symbol: str) -> float:
        """Simple Reddit sentiment proxy using PRAW (free)"""
        try:
            # This is a placeholder - requires PRAW setup
            # Returns sentiment score from -1 (bearish) to 1 (bullish)
            return 0.0
        except:
            return 0.0
    
    def _fetch_twitter_sentiment(self, symbol: str) -> float:
        """Twitter sentiment analysis (requires API setup)"""
        try:
            # Placeholder for Twitter API integration
            return 0.0
        except:
            return 0.0
    
    def _fetch_news_sentiment(self, symbol: str) -> float:
        """News sentiment using NewsAPI free tier"""
        try:
            if not NEWS_API_KEY:
                return 0.0
            
            url = "https://newsapi.org/v2/everything"
            params = {
                "q": symbol,
                "sortBy": "sentiment",
                "language": "en",
                "apiKey": NEWS_API_KEY
            }
            
            # This would need proper NLP for true sentiment
            # For now, returning placeholder
            return 0.0
        except:
            return 0.0
    
    def get_historical_volatility(self, symbol: str, window: int = 252) -> float:
        """Calculate historical volatility"""
        if symbol not in self.data_cache:
            self.fetch_ohlcv(symbol)
        
        data = self.data_cache.get(symbol)
        if data.empty or len(data) < window:
            return 0.0
        
        returns = np.log(data['close'] / data['close'].shift(1)).dropna()
        volatility = returns.std() * np.sqrt(252)  # Annualized
        
        return volatility
    
    def get_correlations(self, symbols: List[str] = None) -> pd.DataFrame:
        """Calculate correlation matrix between symbols"""
        if symbols is None:
            symbols = self.symbols
        
        prices = pd.DataFrame()
        for symbol in symbols:
            if symbol in self.data_cache:
                prices[symbol] = self.data_cache[symbol]['close']
        
        if prices.empty:
            return pd.DataFrame()
        
        returns = np.log(prices / prices.shift(1)).dropna()
        correlation = returns.corr()
        
        return correlation
    
    def get_crypto_data(self, symbol: str = "BTC/USDT") -> pd.DataFrame:
        """Fetch cryptocurrency data (CCXT provides free access to multiple exchanges)"""
        try:
            import ccxt
            exchange = ccxt.binance()  # Free exchange
            ohlcv = exchange.fetch_ohlcv(symbol, timeframe='1d', limit=365)
            df = pd.DataFrame(ohlcv, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
            df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
            return df
        except Exception as e:
            logger.error(f"Error fetching crypto data: {str(e)}")
            return pd.DataFrame()
    
    def validate_data(self, df: pd.DataFrame) -> bool:
        """Validate data quality"""
        if df.empty:
            return False
        
        required_cols = ['open', 'high', 'low', 'close', 'volume']
        if not all(col in df.columns for col in required_cols):
            return False
        
        # Check for extreme values
        if (df['high'] < df['low']).any():
            logger.warning("Invalid data: high < low in some rows")
            return False
        
        if (df['volume'] < 0).any():
            logger.warning("Invalid data: negative volume")
            return False
        
        return True
