"""
Risk Management Module
Portfolio optimization, position sizing, stop losses, etc.
"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize, LinearConstraint, Bounds
import logging
from typing import Dict, Tuple, Optional
from config import *

logging.basicConfig(level=LOG_LEVEL, format=LOG_FORMAT)
logger = logging.getLogger(__name__)

class RiskManager:
    """Advanced risk management system"""
    
    def __init__(self, portfolio_value: float = INITIAL_CAPITAL):
        self.portfolio_value = portfolio_value
        self.positions = {}
        self.stop_losses = {}
        self.take_profits = {}
        
    def calculate_position_size(self, symbol: str, entry_price: float, 
                               stop_loss_price: float) -> int:
        """
        Calculate position size using risk management
        Risk fixed amount per trade
        """
        risk_amount = self.portfolio_value * RISK_PER_TRADE
        price_risk = entry_price - stop_loss_price
        
        if price_risk <= 0:
            return 0
        
        position_size = int(risk_amount / price_risk)
        
        # Apply max position size constraint
        max_position_value = self.portfolio_value * MAX_POSITION_SIZE
        max_shares = int(max_position_value / entry_price)
        
        position_size = min(position_size, max_shares)
        
        return position_size
    
    def set_stop_loss_and_take_profit(self, symbol: str, entry_price: float,
                                     position_size: int) -> Tuple[float, float]:
        """
        Set automatic stop loss and take profit levels
        """
        stop_loss = entry_price * (1 - STOP_LOSS_PCT)
        take_profit = entry_price * (1 + TAKE_PROFIT_PCT)
        
        self.stop_losses[symbol] = stop_loss
        self.take_profits[symbol] = take_profit
        
        return stop_loss, take_profit
    
    def check_stop_loss(self, symbol: str, current_price: float) -> bool:
        """Check if stop loss is triggered"""
        if symbol in self.stop_losses:
            return current_price <= self.stop_losses[symbol]
        return False
    
    def check_take_profit(self, symbol: str, current_price: float) -> bool:
        """Check if take profit is triggered"""
        if symbol in self.take_profits:
            return current_price >= self.take_profits[symbol]
        return False
    
    def update_trailing_stop(self, symbol: str, current_price: float, highest_price: float) -> float:
        """
        Update trailing stop loss
        """
        if not TRAILING_STOP:
            return self.stop_losses.get(symbol, 0)
        
        trailing_level = highest_price * (1 - TRAILING_STOP_PCT)
        
        current_stop = self.stop_losses.get(symbol, 0)
        new_stop = max(current_stop, trailing_level)
        
        self.stop_losses[symbol] = new_stop
        return new_stop


class PortfolioOptimizer:
    """Portfolio optimization using modern portfolio theory"""
    
    def __init__(self, returns_data: pd.DataFrame):
        """
        Initialize optimizer
        
        Args:
            returns_data: DataFrame with daily returns for each symbol
        """
        self.returns = returns_data
        self.cov_matrix = returns_data.cov() * 252  # Annualized
        self.mean_returns = returns_data.mean() * 252  # Annualized
        self.symbols = returns_data.columns.tolist()
        self.n_assets = len(self.symbols)
        
    def optimize_efficient_frontier(self, target_return: Optional[float] = None) -> Dict:
        """
        Find optimal portfolio on efficient frontier
        Uses Markowitz optimization
        """
        if target_return is None:
            target_return = self.mean_returns.mean()
        
        # Objective: minimize variance
        def portfolio_variance(weights):
            return np.dot(weights, np.dot(self.cov_matrix, weights))
        
        # Constraints
        constraints = [
            {'type': 'eq', 'fun': lambda w: np.sum(w) - 1},  # Sum to 1
            {'type': 'eq', 'fun': lambda w: np.dot(w, self.mean_returns) - target_return}
        ]
        
        # Bounds: 0-100% per asset
        bounds = tuple((0, 1) for _ in range(self.n_assets))
        
        # Initial guess: equal weight
        x0 = np.array([1.0 / self.n_assets] * self.n_assets)
        
        # Optimize
        try:
            result = minimize(
                portfolio_variance,
                x0,
                method='SLSQP',
                bounds=bounds,
                constraints=constraints
            )
            
            if result.success:
                weights = result.x
                volatility = np.sqrt(portfolio_variance(weights))
                
                return {
                    'weights': dict(zip(self.symbols, weights)),
                    'expected_return': target_return,
                    'volatility': volatility,
                    'sharpe_ratio': target_return / volatility
                }
        except:
            pass
        
        # Fallback: equal weight
        return {
            'weights': {s: 1.0 / self.n_assets for s in self.symbols},
            'expected_return': self.mean_returns.mean(),
            'volatility': np.sqrt(np.sum(self.cov_matrix.values) / self.n_assets ** 2)
        }
    
    def optimize_max_sharpe(self) -> Dict:
        """
        Find portfolio with maximum Sharpe ratio
        """
        risk_free_rate = 0.02
        
        def neg_sharpe(weights):
            portfolio_return = np.dot(weights, self.mean_returns)
            portfolio_vol = np.sqrt(np.dot(weights, np.dot(self.cov_matrix, weights)))
            sharpe = (portfolio_return - risk_free_rate) / portfolio_vol
            return -sharpe  # Negative because we minimize
        
        constraints = {'type': 'eq', 'fun': lambda w: np.sum(w) - 1}
        bounds = tuple((0, 1) for _ in range(self.n_assets))
        x0 = np.array([1.0 / self.n_assets] * self.n_assets)
        
        try:
            result = minimize(
                neg_sharpe,
                x0,
                method='SLSQP',
                bounds=bounds,
                constraints=constraints
            )
            
            if result.success:
                weights = result.x
                portfolio_return = np.dot(weights, self.mean_returns)
                portfolio_vol = np.sqrt(np.dot(weights, np.dot(self.cov_matrix, weights)))
                
                return {
                    'weights': dict(zip(self.symbols, weights)),
                    'expected_return': portfolio_return,
                    'volatility': portfolio_vol,
                    'sharpe_ratio': (portfolio_return - risk_free_rate) / portfolio_vol
                }
        except:
            pass
        
        # Fallback
        return self.optimize_efficient_frontier()
    
    def optimize_risk_parity(self) -> Dict:
        """
        Find risk parity portfolio
        Each asset contributes equally to portfolio risk
        """
        # Risk parity: weight inversely proportional to volatility
        volatilities = np.sqrt(np.diag(self.cov_matrix))
        weights = 1.0 / volatilities
        weights = weights / weights.sum()
        
        portfolio_return = np.dot(weights, self.mean_returns)
        portfolio_vol = np.sqrt(np.dot(weights, np.dot(self.cov_matrix, weights)))
        
        return {
            'weights': dict(zip(self.symbols, weights)),
            'expected_return': portfolio_return,
            'volatility': portfolio_vol,
            'sharpe_ratio': portfolio_return / portfolio_vol if portfolio_vol > 0 else 0
        }
    
    def get_efficient_frontier(self, num_portfolios: int = 100) -> pd.DataFrame:
        """
        Generate efficient frontier
        """
        results = []
        
        # Generate range of target returns
        min_return = self.mean_returns.min() * 0.5
        max_return = self.mean_returns.max() * 1.2
        target_returns = np.linspace(min_return, max_return, num_portfolios)
        
        for target_return in target_returns:
            portfolio = self.optimize_efficient_frontier(target_return)
            results.append({
                'return': portfolio['expected_return'],
                'volatility': portfolio['volatility'],
                'sharpe_ratio': portfolio.get('sharpe_ratio', 0)
            })
        
        return pd.DataFrame(results)
    
    def rebalance(self, current_positions: Dict[str, float], 
                 target_weights: Dict[str, float], 
                 total_value: float) -> Dict[str, float]:
        """
        Calculate rebalancing trades
        
        Args:
            current_positions: Current holdings {symbol: shares}
            target_weights: Target allocation {symbol: weight}
            total_value: Total portfolio value
        
        Returns:
            Trades to execute {symbol: shares_to_trade}
        """
        trades = {}
        
        for symbol in self.symbols:
            current_value = current_positions.get(symbol, 0)
            target_value = total_value * target_weights.get(symbol, 0)
            
            # Get current price (would need external data in production)
            trade_value = target_value - current_value
            
            trades[symbol] = trade_value
        
        return trades


def calculate_var(returns: np.ndarray, confidence: float = 0.95) -> float:
    """
    Calculate Value at Risk
    """
    return float(np.percentile(returns, (1 - confidence) * 100))


def calculate_cvar(returns: np.ndarray, confidence: float = 0.95) -> float:
    """
    Calculate Conditional Value at Risk (Expected Shortfall)
    """
    var = calculate_var(returns, confidence)
    return float(returns[returns <= var].mean())


def calculate_sortino_ratio(returns: np.ndarray, risk_free_rate: float = 0.02) -> float:
    """
    Calculate Sortino Ratio
    Similar to Sharpe but only penalizes downside volatility
    """
    excess_returns = returns - risk_free_rate / 252
    downside_returns = excess_returns[excess_returns < 0]
    
    downside_volatility = downside_returns.std() * np.sqrt(252)
    excess_return = excess_returns.mean() * 252
    
    if downside_volatility == 0:
        return 0
    
    return excess_return / downside_volatility


def calculate_calmar_ratio(returns: np.ndarray) -> float:
    """
    Calculate Calmar Ratio
    Annual return / Maximum drawdown
    """
    cumulative = np.cumprod(1 + returns)
    running_max = np.maximum.accumulate(cumulative)
    drawdown = (cumulative - running_max) / running_max
    max_drawdown = abs(drawdown.min())
    
    annual_return = (cumulative[-1] / cumulative[0]) ** (252 / len(returns)) - 1
    
    if max_drawdown == 0:
        return 0
    
    return annual_return / max_drawdown
