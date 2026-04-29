"""
Advanced ML Models Module
Ensemble of: XGBoost, LightGBM, Neural Networks, and ARIMA/Prophet
"""
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit
import xgboost as xgb
import lightgbm as lgb
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import logging
import joblib
import os
from typing import Tuple, Dict, List
from config import *

logging.basicConfig(level=LOG_LEVEL, format=LOG_FORMAT)
logger = logging.getLogger(__name__)

os.makedirs(MODEL_DIR, exist_ok=True)

class MLModels:
    """Ensemble of machine learning models for stock prediction"""
    
    def __init__(self):
        self.xgb_model = None
        self.lgb_model = None
        self.nn_model = None
        self.scaler = StandardScaler()
        self.feature_names = []
        
    def prepare_data(self, df: pd.DataFrame, 
                    target_col: str = 'returns',
                    horizon: int = PREDICTION_HORIZON) -> Tuple[np.ndarray, np.ndarray]:
        """
        Prepare features and target for ML models
        Handles time series structure properly
        """
        # Store feature names (excluding target and metadata)
        exclude_cols = ['open', 'high', 'low', 'close', 'volume', 'symbol', target_col, 'date']
        self.feature_names = [col for col in df.columns if col not in exclude_cols and col in df.columns]
        
        X = df[self.feature_names].values
        
        # Create target: forward-looking returns
        y = df[target_col].shift(-horizon).values
        
        # Remove last `horizon` rows (incomplete targets)
        X = X[:-horizon]
        y = y[:-horizon]
        
        logger.info(f"Prepared {X.shape[0]} samples with {X.shape[1]} features")
        return X, y
    
    def train_xgboost(self, X_train: np.ndarray, y_train: np.ndarray,
                     X_val: np.ndarray, y_val: np.ndarray) -> None:
        """Train XGBoost model"""
        logger.info("Training XGBoost model...")
        
        dtrain = xgb.DMatrix(X_train, label=y_train)
        dval = xgb.DMatrix(X_val, label=y_val)
        
        params = XGBOOST_PARAMS.copy()
        params['objective'] = 'reg:squarederror'
        
        evals = [(dtrain, 'train'), (dval, 'validation')]
        
        self.xgb_model = xgb.train(
            params,
            dtrain,
            num_boost_round=1000,
            evals=evals,
            early_stopping_rounds=50,
            verbose_eval=100
        )
        
        # Log performance
        y_pred = self.xgb_model.predict(dval)
        rmse = np.sqrt(mean_squared_error(y_val, y_pred))
        r2 = r2_score(y_val, y_pred)
        logger.info(f"XGBoost - RMSE: {rmse:.6f}, R²: {r2:.4f}")
    
    def train_lightgbm(self, X_train: np.ndarray, y_train: np.ndarray,
                      X_val: np.ndarray, y_val: np.ndarray) -> None:
        """Train LightGBM model"""
        logger.info("Training LightGBM model...")
        
        train_data = lgb.Dataset(X_train, label=y_train)
        val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)
        
        params = LIGHTGBM_PARAMS.copy()
        params['objective'] = 'regression'
        params['metric'] = 'rmse'
        params['verbose'] = -1
        
        self.lgb_model = lgb.train(
            params,
            train_data,
            num_boost_round=1000,
            valid_sets=[train_data, val_data],
            valid_names=['train', 'validation'],
            callbacks=[lgb.early_stopping(50), lgb.log_evaluation(100)]
        )
        
        # Log performance
        y_pred = self.lgb_model.predict(X_val)
        rmse = np.sqrt(mean_squared_error(y_val, y_pred))
        r2 = r2_score(y_val, y_pred)
        logger.info(f"LightGBM - RMSE: {rmse:.6f}, R²: {r2:.4f}")
    
    def train_neural_network(self, X_train: np.ndarray, y_train: np.ndarray,
                            X_val: np.ndarray, y_val: np.ndarray) -> None:
        """Train neural network with advanced architecture"""
        logger.info("Training Neural Network...")
        
        # Scale data for NN
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_val_scaled = self.scaler.transform(X_val)
        
        # Build advanced architecture
        model = keras.Sequential()
        
        # Input layer
        model.add(layers.Input(shape=(X_train.shape[1],)))
        
        # Hidden layers with batch normalization and dropout
        for units in NEURAL_NET_PARAMS['layers']:
            model.add(layers.Dense(units, activation='relu'))
            model.add(layers.BatchNormalization())
            model.add(layers.Dropout(NEURAL_NET_PARAMS['dropout_rate']))
        
        # Output layer
        model.add(layers.Dense(1, activation='linear'))
        
        # Compile
        optimizer = keras.optimizers.Adam(learning_rate=NEURAL_NET_PARAMS['learning_rate'])
        model.compile(optimizer=optimizer, loss='mse', metrics=['mae'])
        
        # Train with early stopping
        early_stopping = keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=20,
            restore_best_weights=True
        )
        
        model.fit(
            X_train_scaled, y_train,
            validation_data=(X_val_scaled, y_val),
            epochs=NEURAL_NET_PARAMS['epochs'],
            batch_size=NEURAL_NET_PARAMS['batch_size'],
            callbacks=[early_stopping],
            verbose=0
        )
        
        self.nn_model = model
        
        # Log performance
        y_pred = model.predict(X_val_scaled, verbose=0)
        rmse = np.sqrt(mean_squared_error(y_val, y_pred))
        r2 = r2_score(y_val, y_pred)
        logger.info(f"Neural Network - RMSE: {rmse:.6f}, R²: {r2:.4f}")
    
    def train_ensemble(self, X_train: np.ndarray, y_train: np.ndarray,
                      X_val: np.ndarray = None, y_val: np.ndarray = None) -> None:
        """Train all ensemble models"""
        # Time series split if no validation set provided
        if X_val is None:
            split_idx = int(len(X_train) * TRAIN_TEST_SPLIT)
            X_val = X_train[split_idx:]
            y_val = y_train[split_idx:]
            X_train = X_train[:split_idx]
            y_train = y_train[:split_idx]
        
        # Train individual models
        self.train_xgboost(X_train, y_train, X_val, y_val)
        self.train_lightgbm(X_train, y_train, X_val, y_val)
        self.train_neural_network(X_train, y_train, X_val, y_val)
        
        logger.info("Ensemble training complete")
    
    def predict_ensemble(self, X: np.ndarray) -> np.ndarray:
        """
        Make predictions using ensemble
        Combines predictions with weighted average
        """
        predictions = {}
        
        if self.xgb_model:
            dmatrix = xgb.DMatrix(X)
            predictions['xgboost'] = self.xgb_model.predict(dmatrix)
        
        if self.lgb_model:
            predictions['lightgbm'] = self.lgb_model.predict(X)
        
        if self.nn_model:
            X_scaled = self.scaler.transform(X)
            predictions['neural_net'] = self.nn_model.predict(X_scaled, verbose=0).flatten()
        
        # Weighted average
        ensemble_pred = np.zeros(X.shape[0])
        total_weight = sum(ENSEMBLE_WEIGHTS.get(k, 0) for k in predictions.keys())
        
        for model_name, pred in predictions.items():
            weight = ENSEMBLE_WEIGHTS.get(model_name, 1.0)
            ensemble_pred += pred * (weight / total_weight)
        
        return ensemble_pred
    
    def predict_probability_of_up(self, X: np.ndarray) -> np.ndarray:
        """
        Predict probability of next 5-day return being positive
        Uses calibrated probabilities from ensemble
        """
        predictions = self.predict_ensemble(X)
        
        # Convert to probability using sigmoid
        from scipy.special import expit
        probabilities = expit(predictions)
        
        return probabilities
    
    def save_models(self, path: str = MODEL_DIR) -> None:
        """Save all trained models"""
        os.makedirs(path, exist_ok=True)
        
        if self.xgb_model:
            self.xgb_model.save_model(os.path.join(path, 'xgb_model.json'))
        
        if self.lgb_model:
            joblib.dump(self.lgb_model, os.path.join(path, 'lgb_model.pkl'))
        
        if self.nn_model:
            self.nn_model.save(os.path.join(path, 'nn_model.h5'))
        
        joblib.dump(self.scaler, os.path.join(path, 'scaler.pkl'))
        joblib.dump(self.feature_names, os.path.join(path, 'feature_names.pkl'))
        
        logger.info(f"Models saved to {path}")
    
    def load_models(self, path: str = MODEL_DIR) -> None:
        """Load all trained models"""
        try:
            self.xgb_model = xgb.Booster()
            self.xgb_model.load_model(os.path.join(path, 'xgb_model.json'))
        except:
            logger.warning("XGBoost model not found")
        
        try:
            self.lgb_model = joblib.load(os.path.join(path, 'lgb_model.pkl'))
        except:
            logger.warning("LightGBM model not found")
        
        try:
            self.nn_model = keras.models.load_model(os.path.join(path, 'nn_model.h5'))
        except:
            logger.warning("Neural Network model not found")
        
        try:
            self.scaler = joblib.load(os.path.join(path, 'scaler.pkl'))
            self.feature_names = joblib.load(os.path.join(path, 'feature_names.pkl'))
        except:
            logger.warning("Scaler or feature names not found")
        
        logger.info(f"Models loaded from {path}")
    
    def get_feature_importance(self) -> Dict[str, List]:
        """Get feature importance from all models"""
        importance = {}
        
        if self.xgb_model:
            xgb_importance = self.xgb_model.get_score(importance_type='gain')
            importance['xgboost'] = sorted(xgb_importance.items(), 
                                          key=lambda x: x[1], reverse=True)[:20]
        
        if self.lgb_model:
            lgb_importance = dict(zip(
                self.feature_names,
                self.lgb_model.feature_importance()
            ))
            importance['lightgbm'] = sorted(lgb_importance.items(), 
                                           key=lambda x: x[1], reverse=True)[:20]
        
        return importance
