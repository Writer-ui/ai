"""
Main Trading Engine
Coordinates everything: data, features, models, signals, execution
"""
import pandas as pd
import numpy as np
import logging
from datetime import datetime
from typing import Dict, List
import json
import os
from config import *
from data_fetcher import DataFetcher
from feature_engineering import FeatureEngineer
from models import MLModels
from backtester import Backtester, SignalGenerator
from risk_manager import RiskManager, PortfolioOptimizer
from continuous_learning import ContinuousLearner, PerformanceAnalyzer

logging.basicConfig(level=LOG_LEVEL, format=LOG_FORMAT)
logger = logging.getLogger(__name__)

# Create directories
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

class TradingEngine:
    """Main trading engine coordinating all components"""
    
    def __init__(self):
        self.data_fetcher = DataFetcher()
        self.feature_engineer = FeatureEngineer()
        self.models = MLModels()
        self.risk_manager = RiskManager()
        self.backtester = Backtester()
        self.signal_generator = SignalGenerator()
        self.continuous_learner = ContinuousLearner(self.models, self.data_fetcher)
        self.performance_analyzer = PerformanceAnalyzer()
        
        self.raw_data = {}
        self.features = {}
        self.predictions = {}
        self.signals = {}
        self.backtest_results = {}
        
        logger.info("Trading Engine initialized")
    
    def run_full_pipeline(self) -> Dict:
        """
        Run complete pipeline:
        1. Fetch data
        2. Engineer features
        3. Train models
        4. Generate signals
        5. Backtest
        6. Optimize portfolio
        """
        logger.info("="*50)
        logger.info("STARTING FULL TRADING PIPELINE")
        logger.info("="*50)
        
        try:
            # Step 1: Fetch data
            logger.info("\n[1/6] Fetching market data...")
            self._fetch_data()
            
            # Step 2: Engineer features
            logger.info("\n[2/6] Engineering features...")
            self._engineer_features()
            
            # Step 3: Train models
            logger.info("\n[3/6] Training ensemble models...")
            self._train_models()
            
            # Step 4: Generate signals
            logger.info("\n[4/6] Generating trading signals...")
            self._generate_signals()
            
            # Step 5: Backtest
            logger.info("\n[5/6] Running backtests...")
            self._run_backtest()
            
            # Step 6: Optimize portfolio
            logger.info("\n[6/6] Optimizing portfolio...")
            self._optimize_portfolio()
            
            logger.info("\n" + "="*50)
            logger.info("PIPELINE COMPLETE")
            logger.info("="*50)
            
            # Print summary
            self._print_summary()
            
            return {
                'status': 'success',
                'backtest_results': self.backtest_results,
                'signals': self.signals,
                'timestamp': datetime.now().isoformat()
            }
            
        except Exception as e:
            logger.error(f"Pipeline error: {str(e)}", exc_info=True)
            return {'status': 'error', 'error': str(e)}
    
    def _fetch_data(self):
        """Fetch market data for all symbols"""
        start_date = BACKTEST_START_DATE
        end_date = BACKTEST_END_DATE
        
        self.raw_data = self.data_fetcher.fetch_multiple(
            symbols=SYMBOLS,
            start_date=start_date,
            end_date=end_date
        )
        
        # Validate data
        valid_symbols = []
        for symbol, df in self.raw_data.items():
            if self.data_fetcher.validate_data(df):
                valid_symbols.append(symbol)
                logger.info(f"✓ {symbol}: {len(df)} rows")
            else:
                logger.warning(f"✗ {symbol}: Invalid data")
        
        if not valid_symbols:
            raise Exception("No valid data fetched")
        
        # Keep only valid symbols
        self.raw_data = {s: self.raw_data[s] for s in valid_symbols if s in self.raw_data}
    
    def _engineer_features(self):
        """Engineer features for all symbols"""
        self.features = {}
        
        for symbol, df in self.raw_data.items():
            try:
                features = self.feature_engineer.create_features(df)
                self.features[symbol] = features
                logger.info(f"✓ {symbol}: {len(features.columns)} features created")
            except Exception as e:
                logger.error(f"✗ {symbol}: Feature engineering failed - {str(e)}")
    
    def _train_models(self):
        """Train ensemble models on features"""
        if not self.features:
            raise Exception("No features available for training")
        
        # Combine all features
        combined_features = pd.concat(self.features.values(), ignore_index=False)
        combined_features = combined_features.dropna()
        
        logger.info(f"Training on {len(combined_features)} samples")
        
        # Prepare data
        X, y = self.models.prepare_data(combined_features)
        
        # Train ensemble
        self.models.train_ensemble(X, y)
        
        # Save models
        self.models.save_models()
    
    def _generate_signals(self):
        """Generate trading signals from predictions"""
        self.signals = {}
        
        for symbol, df in self.features.items():
            try:
                X = df.drop(columns=['close', 'open', 'high', 'low', 'volume', 'returns', 'symbol'], errors='ignore').values
                
                probs = self.models.predict_probability_of_up(X)
                
                # Create DataFrame with predictions
                pred_df = pd.DataFrame({'prob': probs}, index=df.index)
                
                # Generate signals
                signal_df = self.signal_generator.generate_signals(
                    {symbol: probs},
                    {symbol: df}
                )
                
                self.signals[symbol] = signal_df[symbol]
                
                num_buy = (signal_df[symbol]['signal'] == 1).sum()
                num_sell = (signal_df[symbol]['signal'] == -1).sum()
                logger.info(f"✓ {symbol}: {num_buy} buy, {num_sell} sell signals")
            except Exception as e:
                logger.error(f"✗ {symbol}: Signal generation failed - {str(e)}")
    
    def _run_backtest(self):
        """Run backtests with generated signals"""
        if not self.signals:
            raise Exception("No signals available for backtesting")
        
        results = self.backtester.backtest(self.signals, self.raw_data)
        self.backtest_results = results
        
        metrics = results['metrics']
        logger.info(f"\nBacktest Results:")
        logger.info(f"  Total Return: {metrics['total_return']*100:.2f}%")
        logger.info(f"  Annual Return: {metrics['annual_return']*100:.2f}%")
        logger.info(f"  Sharpe Ratio: {metrics['sharpe_ratio']:.2f}")
        logger.info(f"  Max Drawdown: {metrics['max_drawdown']*100:.2f}%")
        logger.info(f"  Win Rate: {metrics['win_rate']*100:.1f}%")
        logger.info(f"  Trades: {metrics['num_trades']}")
    
    def _optimize_portfolio(self):
        """Optimize portfolio allocation"""
        try:
            # Calculate returns for symbols
            returns_df = pd.DataFrame()
            for symbol, df in self.raw_data.items():
                returns_df[symbol] = df['close'].pct_change()
            
            returns_df = returns_df.dropna()
            
            # Optimize
            optimizer = PortfolioOptimizer(returns_df)
            
            if OPTIMIZATION_METHOD == 'efficient_frontier':
                result = optimizer.optimize_efficient_frontier(TARGET_VOLATILITY)
            elif OPTIMIZATION_METHOD == 'max_sharpe':
                result = optimizer.optimize_max_sharpe()
            else:
                result = optimizer.optimize_risk_parity()
            
            logger.info(f"\nOptimal Weights ({OPTIMIZATION_METHOD}):")
            for symbol, weight in sorted(result['weights'].items(), 
                                        key=lambda x: x[1], reverse=True)[:10]:
                logger.info(f"  {symbol}: {weight*100:.1f}%")
            
            logger.info(f"Expected Return: {result['expected_return']*100:.2f}%")
            logger.info(f"Volatility: {result['volatility']*100:.2f}%")
            logger.info(f"Sharpe Ratio: {result.get('sharpe_ratio', 0):.2f}")
            
        except Exception as e:
            logger.warning(f"Portfolio optimization failed: {str(e)}")
    
    def _print_summary(self):
        """Print pipeline summary"""
        summary = f"""
╔════════════════════════════════════════────════════════════════╗
║                   AI STOCK BOT PIPELINE SUMMARY                ║
╠════════════════════════════════════════════════════════════════╣
║ Data Points Processed: {len(self.raw_data)} symbols
║ Features Engineered: {sum(len(df.columns) for df in self.features.values())} features total
║ Models Trained: Ensemble (XGBoost, LightGBM, Neural Net)
║ Trading Signals: {sum(len(df) for df in self.signals.values())} signals generated
║ Backtest Period: {BACKTEST_START_DATE} to {BACKTEST_END_DATE}
║ 
║ PERFORMANCE METRICS:
║   Final Portfolio Value: ${self.backtest_results['final_value']:,.2f}
║   Total Return: {self.backtest_results['total_return']*100:.2f}%
║   Sharpe Ratio: {self.backtest_results['metrics']['sharpe_ratio']:.2f}
║   Max Drawdown: {self.backtest_results['metrics']['max_drawdown']*100:.2f}%
║   Win Rate: {self.backtest_results['metrics']['win_rate']*100:.1f}%
║   Number of Trades: {self.backtest_results['metrics']['num_trades']}
║
╚════════════════════════════════════════════════════════════════╝
"""
        print(summary)
        logger.info(summary)
    
    def save_results(self, filename: str = None):
        """Save results to file"""
        if filename is None:
            filename = f"results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        
        filepath = os.path.join(LOG_DIR, filename)
        
        results = {
            'timestamp': datetime.now().isoformat(),
            'backtest_results': {
                'metrics': self.backtest_results.get('metrics', {}),
                'final_value': self.backtest_results.get('final_value', 0),
                'total_return': self.backtest_results.get('total_return', 0)
            },
            'signals_summary': {
                symbol: {
                    'buy_signals': int((df['signal'] == 1).sum()),
                    'sell_signals': int((df['signal'] == -1).sum())
                }
                for symbol, df in self.signals.items()
            }
        }
        
        with open(filepath, 'w') as f:
            json.dump(results, f, indent=2)
        
        logger.info(f"Results saved to {filepath}")


if __name__ == "__main__":
    engine = TradingEngine()
    results = engine.run_full_pipeline()
    engine.save_results()
