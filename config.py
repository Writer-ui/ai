"""
Configuration file for AI Stock Bot
"""
import os
from dotenv import load_dotenv

load_dotenv()

# ============ API KEYS (Free Services) ============
ALPHA_VANTAGE_KEY = os.getenv("ALPHA_VANTAGE_KEY", "demo")  # Free tier available
FINNHUB_KEY = os.getenv("FINNHUB_KEY", "")  # Free tier available
NEWS_API_KEY = os.getenv("NEWS_API_KEY", "")  # Free tier for sentiment

# ============ TRADING PARAMETERS ============
SYMBOLS = ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "TSLA"]  # Stocks to trade
INITIAL_CAPITAL = 100000  # Starting capital in USD
TIME_FRAMES = ["daily"]  # Can add: 15min, 60min
MAX_POSITION_SIZE = 0.1  # Max 10% of portfolio per stock
MIN_POSITION_SIZE = 0.01  # Min 1% of portfolio per stock
RISK_PER_TRADE = 0.02  # Risk 2% per trade
MAX_DRAWDOWN = 0.2  # Maximum 20% drawdown allowed

# ============ MODEL CONFIGURATION ============
MODEL_TYPE = "ensemble"  # ensemble, xgboost, lightgbm, neural_net
LOOKBACK_DAYS = 252  # 1 year of data for features
PREDICTION_HORIZON = 5  # Predict 5 days ahead
TRAIN_TEST_SPLIT = 0.8
VALIDATION_SPLIT = 0.15

# Ensemble model weights
ENSEMBLE_WEIGHTS = {
    "xgboost": 0.35,
    "lightgbm": 0.35,
    "neural_net": 0.20,
    "arima": 0.10
}

# ============ BACKTESTING ============
BACKTEST_START_DATE = "2020-01-01"
BACKTEST_END_DATE = "2024-12-31"
COMMISSION = 0.001  # 0.1% commission per trade
SLIPPAGE = 0.0005  # 0.05% slippage

# ============ ML HYPERPARAMETERS ============
XGBOOST_PARAMS = {
    "max_depth": 6,
    "learning_rate": 0.1,
    "n_estimators": 500,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0
}

LIGHTGBM_PARAMS = {
    "num_leaves": 31,
    "learning_rate": 0.05,
    "n_estimators": 500,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "lambda_l1": 0.1,
    "lambda_l2": 0.1
}

NEURAL_NET_PARAMS = {
    "layers": [256, 128, 64, 32],
    "dropout_rate": 0.3,
    "batch_size": 32,
    "epochs": 100,
    "learning_rate": 0.001
}

# ============ FEATURE ENGINEERING ============
# Technical indicators
INDICATORS = {
    "rsi_period": 14,
    "macd_fast": 12,
    "macd_slow": 26,
    "macd_signal": 9,
    "bb_period": 20,
    "bb_stdev": 2,
    "atr_period": 14,
    "adx_period": 14,
    "stoch_period": 14,
    "vpt_period": 14,
}

# ============ CONTINUOUS LEARNING ============
RETRAIN_FREQUENCY = 7  # Retrain every 7 days
OPTIMIZE_HYPERPARAMS = True  # Use Optuna for hyperparameter optimization
OPTIMIZE_TRIALS = 50  # Number of trials for Optuna

# ============ PORTFOLIO OPTIMIZATION ============
OPTIMIZATION_METHOD = "efficient_frontier"  # or "risk_parity", "max_sharpe"
TARGET_VOLATILITY = 0.15  # Target 15% annual volatility
REBALANCE_FREQUENCY = 30  # Rebalance every 30 days

# ============ RISK MANAGEMENT ============
USE_STOP_LOSS = True
STOP_LOSS_PCT = 0.05  # 5% stop loss
USE_TAKE_PROFIT = True
TAKE_PROFIT_PCT = 0.15  # 15% take profit
TRAILING_STOP = True
TRAILING_STOP_PCT = 0.03  # 3% trailing stop

# ============ SENTIMENT ANALYSIS ============
USE_SENTIMENT = True
SENTIMENT_WEIGHT = 0.15  # 15% of decision from sentiment

# ============ TRADING HOURS ============
TRADING_START_TIME = "09:30"  # Market open
TRADING_END_TIME = "16:00"  # Market close
TIMEZONE = "US/Eastern"

# ============ DATABASE & STORAGE ============
DATA_DIR = "./data"
MODEL_DIR = "./models"
LOG_DIR = "./logs"
CACHE_DIR = "./cache"

# ============ LOGGING ============
LOG_LEVEL = "INFO"
LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
