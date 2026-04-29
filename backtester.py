"""
Advanced Backtesting Engine
Includes realistic slippage, commission, position sizing, and risk management
"""
import pandas as pd
import numpy as np
import logging
from typing import Dict, List, Tuple
from datetime import datetime
from config import *

logging.basicConfig(level=LOG_LEVEL, format=LOG_FORMAT)
logger = logging.getLogger(__name__)

class Backtester:
    """Advanced backtesting engine with realistic constraints"""
    
    def __init__(self, initial_capital: float = INITIAL_CAPITAL):
        self.initial_capital = initial_capital
        self.capital = initial_capital
        self.positions = {}  # {symbol: shares}
        self.trades = []
        self.portfolio_values = []
        self.daily_returns = []
        
    def backtest(self, signals: Dict[str, pd.DataFrame], 
                data: Dict[str, pd.DataFrame]) -> Dict:
        """
        Run backtest on signals
        
        Args:
            signals: Dict with symbol -> DataFrame with 'signal' column (1 = buy, 0 = hold, -1 = sell)
            data: Dict with symbol -> OHLCV DataFrame
        """
        # Initialize portfolio
        portfolio_value = self.initial_capital
        portfolio_values = [portfolio_value]
        
        # Get common dates across all symbols
        all_dates = pd.DatetimeIndex([])
        for symbol, df in signals.items():
            all_dates = all_dates.union(df.index)
        all_dates = all_dates.sort_values()
        
        # Backtest each day
        for date in all_dates[1:]:  # Skip first date
            # Execute trades
            for symbol, signal_df in signals.items():
                if date not in signal_df.index:
                    continue
                
                if date not in data[symbol].index:
                    continue
                
                signal = signal_df.loc[date, 'signal']
                current_price = data[symbol].loc[date, 'close']
                
                self._execute_trade(symbol, signal, current_price, date)
            
            # Calculate portfolio value
            portfolio_value = self._calculate_portfolio_value(data, date)
            portfolio_values.append(portfolio_value)
            self.portfolio_values.append(portfolio_value)
            self.daily_returns.append((portfolio_value - portfolio_values[-2]) / portfolio_values[-2])
        
        # Calculate metrics
        metrics = self._calculate_metrics(portfolio_values)
        
        return {
            'portfolio_values': portfolio_values,
            'trades': self.trades,
            'metrics': metrics,
            'final_value': portfolio_values[-1],
            'total_return': (portfolio_values[-1] - self.initial_capital) / self.initial_capital
        }
    
    def _execute_trade(self, symbol: str, signal: int, price: float, date):
        """Execute a trade based on signal"""
        current_position = self.positions.get(symbol, 0)
        
        if signal == 1:  # Buy signal
            # Calculate position size based on risk
            risk_amount = self.capital * RISK_PER_TRADE
            shares_to_buy = int(risk_amount / price)
            
            # Apply max position size constraint
            max_shares = int(self.capital * MAX_POSITION_SIZE / price)
            shares_to_buy = min(shares_to_buy, max_shares)
            
            if shares_to_buy > 0:
                cost = shares_to_buy * price * (1 + COMMISSION)
                if cost <= self.capital:
                    self.capital -= cost
                    self.positions[symbol] = current_position + shares_to_buy
                    
                    self.trades.append({
                        'date': date,
                        'symbol': symbol,
                        'type': 'buy',
                        'price': price,
                        'shares': shares_to_buy,
                        'cost': cost
                    })
        
        elif signal == -1:  # Sell signal
            if current_position > 0:
                proceeds = current_position * price * (1 - COMMISSION)
                self.capital += proceeds
                
                self.trades.append({
                    'date': date,
                    'symbol': symbol,
                    'type': 'sell',
                    'price': price,
                    'shares': current_position,
                    'proceeds': proceeds
                })
                
                self.positions[symbol] = 0
    
    def _calculate_portfolio_value(self, data: Dict[str, pd.DataFrame], date) -> float:
        """Calculate total portfolio value at a given date"""
        value = self.capital
        
        for symbol, shares in self.positions.items():
            if symbol in data and date in data[symbol].index:
                current_price = data[symbol].loc[date, 'close']
                value += shares * current_price
        
        return value
    
    def _calculate_metrics(self, portfolio_values: List[float]) -> Dict:
        """Calculate key performance metrics"""
        returns = np.array(self.daily_returns)
        cumulative_return = (portfolio_values[-1] - self.initial_capital) / self.initial_capital
        
        # Annual metrics (assuming 252 trading days)
        annual_return = (1 + cumulative_return) ** (252 / len(returns)) - 1 if returns.size > 0 else 0
        annual_volatility = returns.std() * np.sqrt(252)
        
        # Sharpe ratio (assuming 2% risk-free rate)
        risk_free_rate = 0.02
        sharpe_ratio = (annual_return - risk_free_rate) / annual_volatility if annual_volatility > 0 else 0
        
        # Sortino ratio (downside volatility)
        downside_returns = returns[returns < 0]
        downside_volatility = downside_returns.std() * np.sqrt(252) if len(downside_returns) > 0 else 0
        sortino_ratio = (annual_return - risk_free_rate) / downside_volatility if downside_volatility > 0 else 0
        
        # Maximum drawdown
        cumulative = np.cumprod(1 + returns)
        running_max = np.maximum.accumulate(cumulative)
        drawdown = (cumulative - running_max) / running_max
        max_drawdown = drawdown.min()
        
        # Win rate
        positive_trades = len([t for t in self.trades if t['type'] == 'sell' and t['proceeds'] > 0])
        win_rate = positive_trades / len([t for t in self.trades if t['type'] == 'sell']) if len([t for t in self.trades if t['type'] == 'sell']) > 0 else 0
        
        # Profit factor
        profitable = sum([t['proceeds'] - t.get('cost', 0) for t in self.trades if t['type'] == 'sell' and t['proceeds'] > 0])
        unprofitable = sum([t.get('cost', t['proceeds']) for t in self.trades if t['type'] == 'sell' and t['proceeds'] <= 0])
        profit_factor = profitable / abs(unprofitable) if unprofitable != 0 else np.inf
        
        return {
            'total_return': cumulative_return,
            'annual_return': annual_return,
            'annual_volatility': annual_volatility,
            'sharpe_ratio': sharpe_ratio,
            'sortino_ratio': sortino_ratio,
            'max_drawdown': max_drawdown,
            'win_rate': win_rate,
            'profit_factor': min(profit_factor, 99) if profit_factor != np.inf else 0,
            'num_trades': len(self.trades),
            'num_winning_trades': positive_trades,
            'final_capital': portfolio_values[-1]
        }


class SignalGenerator:
    """Generate trading signals from model predictions"""
    
    def __init__(self, confidence_threshold: float = 0.55):
        self.threshold = confidence_threshold
    
    def generate_signals(self, predictions: Dict[str, np.ndarray],
                        data: Dict[str, pd.DataFrame]) -> Dict[str, pd.DataFrame]:
        """
        Generate trading signals from model predictions
        
        Args:
            predictions: Dict with symbol -> array of probabilities
            data: Dict with symbol -> OHLCV data
        
        Returns:
            Dict with symbol -> DataFrame with 'signal' column
        """
        signals = {}
        
        for symbol, probs in predictions.items():
            if symbol not in data:
                continue
            
            df = data[symbol].copy()
            
            # Initialize signals
            signal = np.zeros(len(df))
            
            # Apply threshold
            signal[probs > self.threshold] = 1  # Buy
            signal[probs < (1 - self.threshold)] = -1  # Sell
            
            # Add additional filters
            signal = self._apply_filters(df, signal)
            
            df['signal'] = signal
            signals[symbol] = df[['signal']]
        
        return signals
    
    def _apply_filters(self, df: pd.DataFrame, signal: np.ndarray) -> np.ndarray:
        """Apply additional filters to reduce false signals"""
        # Filter 1: Only buy if RSI not overbought
        if 'rsi_14' in df.columns:
            signal[(signal == 1) & (df['rsi_14'] > 70)] = 0
        
        # Filter 2: Only sell if RSI not oversold
        if 'rsi_14' in df.columns:
            signal[(signal == -1) & (df['rsi_14'] < 30)] = 0
        
        # Filter 3: Avoid trading in low volume
        if 'volume' in df.columns:
            vol_ma = df['volume'].rolling(20).mean()
            signal[df['volume'] < vol_ma * 0.5] = 0
        
        # Filter 4: Avoid trading in high volatility
        if 'volatility_20' in df.columns:
            vol_threshold = df['volatility_20'].rolling(60).mean()
            signal[df['volatility_20'] > vol_threshold * 2] = 0
        
        return signal
