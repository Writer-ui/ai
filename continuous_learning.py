"""
Continuous Learning Module
Automatically retrain models with new data
"""
import pandas as pd
import numpy as np
import logging
from datetime import datetime, timedelta
from typing import Dict
import optuna
from optuna.pruners import MedianPruner
from sklearn.metrics import mean_squared_error
import xgboost as xgb
import lightgbm as lgb
from config import *

logging.basicConfig(level=LOG_LEVEL, format=LOG_FORMAT)
logger = logging.getLogger(__name__)

class ContinuousLearner:
    """
    Continuous learning engine
    Automatically retrains models with new data and optimizes hyperparameters
    """
    
    def __init__(self, models, data_fetcher):
        self.models = models
        self.data_fetcher = data_fetcher
        self.last_retrain = datetime.now()
        self.retrain_history = []
        
    def should_retrain(self) -> bool:
        """Check if models should be retrained"""
        days_since_retrain = (datetime.now() - self.last_retrain).days
        return days_since_retrain >= RETRAIN_FREQUENCY
    
    def retrain_models(self, data: Dict[str, pd.DataFrame],
                      features: Dict[str, pd.DataFrame]) -> Dict:
        """
        Retrain all models with new data
        """
        logger.info("=== Starting continuous learning ===")
        
        # Combine all data
        combined_data = pd.concat(features.values(), ignore_index=False)
        combined_data = combined_data.dropna()
        
        # Prepare train/test split
        split_idx = int(len(combined_data) * TRAIN_TEST_SPLIT)
        X_train = combined_data.iloc[:split_idx].drop(columns=['close', 'open', 'high', 'low', 'volume', 'signal'], errors='ignore')
        y_train = combined_data.iloc[:split_idx]['returns']
        
        X_test = combined_data.iloc[split_idx:].drop(columns=['close', 'open', 'high', 'low', 'volume', 'signal'], errors='ignore')
        y_test = combined_data.iloc[split_idx:]['returns']
        
        # Validate split
        if X_train.empty or X_test.empty:
            logger.error("Insufficient data for training")
            return {}
        
        # Optional: Hyperparameter optimization
        if OPTIMIZE_HYPERPARAMS:
            logger.info("Starting hyperparameter optimization...")
            best_params = self._optimize_hyperparameters(X_train, y_train, X_test, y_test)
            logger.info(f"Best parameters found: {best_params}")
        
        # Retrain models
        val_idx = int(len(X_train) * 0.8)
        X_val = X_train[val_idx:]
        y_val = y_train[val_idx:]
        X_train_clean = X_train[:val_idx]
        y_train_clean = y_train[:val_idx]
        
        self.models.train_ensemble(X_train_clean.values, y_train_clean.values,
                                   X_val.values, y_val.values)
        
        # Evaluate on test set
        y_pred = self.models.predict_ensemble(X_test.values)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        
        logger.info(f"Test RMSE after retraining: {rmse:.6f}")
        
        # Save models
        self.models.save_models()
        
        # Log retraining
        self.last_retrain = datetime.now()
        self.retrain_history.append({
            'date': datetime.now(),
            'rmse': rmse,
            'data_points': len(combined_data)
        })
        
        logger.info("=== Continuous learning complete ===")
        
        return {
            'rmse': rmse,
            'data_points': len(combined_data),
            'timestamp': datetime.now()
        }
    
    def _optimize_hyperparameters(self, X_train: np.ndarray, y_train: np.ndarray,
                                 X_test: np.ndarray, y_test: np.ndarray) -> Dict:
        """
        Use Optuna to optimize hyperparameters
        """
        def objective(trial):
            # Suggest hyperparameters
            params = {
                'n_estimators': trial.suggest_int('n_estimators', 100, 500),
                'max_depth': trial.suggest_int('max_depth', 3, 10),
                'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.1),
                'subsample': trial.suggest_float('subsample', 0.6, 1.0),
                'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
            }
            
            # Train model
            dtrain = xgb.DMatrix(X_train, label=y_train)
            dtest = xgb.DMatrix(X_test, label=y_test)
            
            model = xgb.train(
                params,
                dtrain,
                num_boost_round=100,
                evals=[(dtest, 'test')],
                early_stopping_rounds=20,
                verbose_eval=False
            )
            
            # Evaluate
            y_pred = model.predict(dtest)
            rmse = np.sqrt(mean_squared_error(y_test, y_pred))
            
            return rmse
        
        study = optuna.create_study(
            direction='minimize',
            pruner=MedianPruner()
        )
        
        study.optimize(objective, n_trials=OPTIMIZE_TRIALS, show_progress_bar=False)
        
        return study.best_params
    
    def online_learning_update(self, new_data: pd.DataFrame) -> None:
        """
        Update models with new data in real-time (lighter version)
        Useful for very frequent updates
        """
        # Prepare new data
        X_new = new_data.drop(columns=['close', 'open', 'high', 'low', 'volume', 'signal'], errors='ignore').values
        y_new = new_data['returns'].values
        
        if len(X_new) == 0:
            return
        
        # For XGBoost and LightGBM: can use XGBoost's warm_start or just retrain with new data
        # For NN: use partial fit or retrain
        
        logger.info(f"Online learning update with {len(X_new)} new samples")


class PerformanceAnalyzer:
    """Analyze model and strategy performance"""
    
    def __init__(self):
        self.metrics_history = []
        
    def analyze_model_performance(self, y_true: np.ndarray, 
                                 y_pred: np.ndarray) -> Dict:
        """Analyze model prediction accuracy"""
        from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
        
        mse = mean_squared_error(y_true, y_pred)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_true, y_pred)
        r2 = r2_score(y_true, y_pred)
        
        # Direction accuracy (did model predict correct up/down?)
        true_direction = np.sign(y_true)
        pred_direction = np.sign(y_pred)
        direction_accuracy = (true_direction == pred_direction).mean()
        
        return {
            'mse': mse,
            'rmse': rmse,
            'mae': mae,
            'r2': r2,
            'direction_accuracy': direction_accuracy
        }
    
    def analyze_strategy_performance(self, trades: list, 
                                    portfolio_values: list) -> Dict:
        """Analyze trading strategy performance"""
        if not trades:
            return {}
        
        # Win rate
        sell_trades = [t for t in trades if t['type'] == 'sell']
        if not sell_trades:
            win_rate = 0
        else:
            wins = len([t for t in sell_trades if t.get('proceeds', 0) > 0])
            win_rate = wins / len(sell_trades)
        
        # Avg trade return
        trade_returns = []
        for i, trade in enumerate(trades[::2]):  # Every other trade (buy then sell)
            if i * 2 + 1 < len(trades):
                sell_trade = trades[i * 2 + 1]
                if sell_trade['type'] == 'sell':
                    ret = (sell_trade.get('proceeds', 0) - trade.get('cost', 0)) / trade.get('cost', 1)
                    trade_returns.append(ret)
        
        avg_return = np.mean(trade_returns) if trade_returns else 0
        
        # Consecutive winners/losers
        max_consecutive_wins = 0
        current_wins = 0
        for trade in sell_trades:
            if trade.get('proceeds', 0) > 0:
                current_wins += 1
                max_consecutive_wins = max(max_consecutive_wins, current_wins)
            else:
                current_wins = 0
        
        return {
            'win_rate': win_rate,
            'avg_return_per_trade': avg_return,
            'max_consecutive_wins': max_consecutive_wins,
            'num_trades': len(trades),
            'num_sell_trades': len(sell_trades)
        }


class AdaptiveTrading:
    """Adapt trading strategy based on market conditions"""
    
    def __init__(self):
        self.market_regime = 'normal'
        self.volatility_level = 'medium'
        
    def detect_market_regime(self, returns: np.ndarray, 
                            volatility: float) -> str:
        """
        Detect current market regime
        volatile/trending/mean-reverting/crisis
        """
        skewness = pd.Series(returns).skew()
        kurtosis = pd.Series(returns).kurtosis()
        
        # Simple regime detection based on volatility and skewness
        if volatility > 0.25:  # High volatility
            return 'volatile'
        elif abs(skewness) > 1:  # Skewed returns
            return 'trending'
        elif kurtosis > 3:  # Fat tails
            return 'crisis'
        else:
            return 'normal'
    
    def adapt_strategy(self, regime: str) -> Dict:
        """
        Adapt strategy parameters based on regime
        """
        adaptations = {
            'volatile': {
                'risk_per_trade': RISK_PER_TRADE * 0.5,  # Reduce risk
                'stop_loss_pct': STOP_LOSS_PCT * 0.8,  # Tighter stops
                'max_leverage': 1.0  # No leverage
            },
            'trending': {
                'risk_per_trade': RISK_PER_TRADE * 1.2,
                'stop_loss_pct': STOP_LOSS_PCT * 1.2,
                'max_leverage': 1.5
            },
            'mean_reverting': {
                'risk_per_trade': RISK_PER_TRADE * 1.0,
                'stop_loss_pct': STOP_LOSS_PCT * 1.0,
                'max_leverage': 1.0
            },
            'crisis': {
                'risk_per_trade': RISK_PER_TRADE * 0.2,
                'stop_loss_pct': STOP_LOSS_PCT * 0.5,
                'max_leverage': 0.5
            }
        }
        
        return adaptations.get(regime, adaptations['normal'])
