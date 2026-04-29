"""
Monitoring Dashboard
Real-time visualization and monitoring using Dash/Plotly
"""
import dash
from dash import dcc, html, Input, Output, State
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import logging
from config import *

logging.basicConfig(level=LOG_LEVEL, format=LOG_FORMAT)
logger = logging.getLogger(__name__)

class Dashboard:
    """Real-time monitoring dashboard"""
    
    def __init__(self, engine=None):
        self.engine = engine
        self.app = dash.Dash(__name__)
        self.setup_layout()
        self.setup_callbacks()
    
    def setup_layout(self):
        """Setup dashboard layout"""
        self.app.layout = html.Div(
            [
                html.H1("🤖 AI Stock Bot Dashboard", style={'textAlign': 'center', 'margin': '20px'}),
                
                # Summary cards
                html.Div(
                    id='summary-cards',
                    children=[
                        self._create_metric_card('Portfolio Value', '$100,000', '#2ecc71'),
                        self._create_metric_card('Daily P&L', '+2.35%', '#3498db'),
                        self._create_metric_card('Sharpe Ratio', '1.85', '#e74c3c'),
                        self._create_metric_card('Max Drawdown', '-12.5%', '#f39c12'),
                    ],
                    style={
                        'display': 'grid',
                        'gridTemplateColumns': 'repeat(4, 1fr)',
                        'gap': '20px',
                        'margin': '20px'
                    }
                ),
                
                # Charts row 1
                html.Div(
                    [
                        dcc.Graph(id='portfolio-chart'),
                        dcc.Graph(id='returns-dist')
                    ],
                    style={'display': 'grid', 'gridTemplateColumns': '1fr 1fr', 'gap': '20px', 'margin': '20px'}
                ),
                
                # Charts row 2
                html.Div(
                    [
                        dcc.Graph(id='signal-distribution'),
                        dcc.Graph(id='correlation-heatmap')
                    ],
                    style={'display': 'grid', 'gridTemplateColumns': '1fr 1fr', 'gap': '20px', 'margin': '20px'}
                ),
                
                # Charts row 3
                html.Div(
                    [
                        dcc.Graph(id='drawdown-chart'),
                        dcc.Graph(id='trades-chart')
                    ],
                    style={'display': 'grid', 'gridTemplateColumns': '1fr 1fr', 'gap': '20px', 'margin': '20px'}
                ),
                
                # Controls
                html.Div(
                    [
                        html.Label('Time Period:'),
                        dcc.Dropdown(
                            id='period-selector',
                            options=[
                                {'label': '1 Month', 'value': '30d'},
                                {'label': '3 Months', 'value': '90d'},
                                {'label': '6 Months', 'value': '180d'},
                                {'label': '1 Year', 'value': '1y'},
                                {'label': 'All', 'value': 'all'}
                            ],
                            value='3m',
                            style={'width': '200px'}
                        ),
                        html.Button('Refresh', id='refresh-button', n_clicks=0, style={'marginLeft': '20px'}),
                    ],
                    style={'margin': '20px'}
                ),
                
                # Auto-refresh
                dcc.Interval(id='interval-component', interval=300000, n_intervals=0)  # 5 min
            ],
            style={'fontFamily': 'Arial, sans-serif', 'backgroundColor': '#f5f5f5', 'minHeight': '100vh'}
        )
    
    def _create_metric_card(self, title: str, value: str, color: str) -> html.Div:
        """Create a metric card"""
        return html.Div(
            [
                html.H4(title, style={'color': '#666', 'marginBottom': '10px'}),
                html.H2(value, style={'color': color, 'margin': '0'})
            ],
            style={
                'backgroundColor': 'white',
                'padding': '20px',
                'borderRadius': '8px',
                'boxShadow': '0 2px 4px rgba(0,0,0,0.1)'
            }
        )
    
    def setup_callbacks(self):
        """Setup dashboard callbacks"""
        
        @self.app.callback(
            [Output('portfolio-chart', 'figure'),
             Output('returns-dist', 'figure'),
             Output('signal-distribution', 'figure'),
             Output('correlation-heatmap', 'figure'),
             Output('drawdown-chart', 'figure'),
             Output('trades-chart', 'figure')],
            [Input('period-selector', 'value'),
             Input('refresh-button', 'n_clicks'),
             Input('interval-component', 'n_intervals')]
        )
        def update_charts(period, n_clicks, n_intervals):
            if self.engine is None:
                return {}, {}, {}, {}, {}, {}
            
            # Portfolio value chart
            if 'portfolio_values' in self.engine.backtest_results:
                portfolio_values = self.engine.backtest_results['portfolio_values']
                fig_portfolio = go.Figure()
                fig_portfolio.add_trace(
                    go.Scatter(y=portfolio_values, mode='lines', name='Portfolio Value')
                )
                fig_portfolio.update_layout(title='Portfolio Value Over Time', hovermode='x')
            else:
                fig_portfolio = {}
            
            # Returns distribution
            if 'daily_returns' in self.engine.backtester.__dict__:
                returns = self.engine.backtester.daily_returns
                fig_returns = go.Figure()
                fig_returns.add_trace(
                    go.Histogram(x=returns, nbinsx=50, name='Daily Returns')
                )
                fig_returns.update_layout(title='Returns Distribution', xaxis_title='Return', yaxis_title='Frequency')
            else:
                fig_returns = {}
            
            # Signal distribution
            if self.engine.signals:
                signal_counts = {}
                for symbol, df in self.engine.signals.items():
                    buy = (df['signal'] == 1).sum()
                    sell = (df['signal'] == -1).sum()
                    signal_counts[symbol] = {'buy': buy, 'sell': sell}
                
                symbols = list(signal_counts.keys())
                buys = [signal_counts[s]['buy'] for s in symbols]
                sells = [signal_counts[s]['sell'] for s in symbols]
                
                fig_signals = go.Figure(data=[
                    go.Bar(name='Buy', x=symbols, y=buys),
                    go.Bar(name='Sell', x=symbols, y=sells)
                ])
                fig_signals.update_layout(title='Trading Signals by Symbol', barmode='group')
            else:
                fig_signals = {}
            
            # Correlation heatmap
            if self.engine.raw_data:
                returns_df = pd.DataFrame()
                for symbol, df in self.engine.raw_data.items():
                    returns_df[symbol] = df['close'].pct_change()
                
                corr_matrix = returns_df.corr()
                
                fig_heatmap = go.Figure(data=go.Heatmap(
                    z=corr_matrix.values,
                    x=corr_matrix.columns,
                    y=corr_matrix.columns,
                    colorscale='RdBu'
                ))
                fig_heatmap.update_layout(title='Correlation Matrix')
            else:
                fig_heatmap = {}
            
            # Drawdown chart
            if 'daily_returns' in self.engine.backtester.__dict__:
                returns = np.array(self.engine.backtester.daily_returns)
                cumulative = np.cumprod(1 + returns)
                running_max = np.maximum.accumulate(cumulative)
                drawdown = (cumulative - running_max) / running_max * 100
                
                fig_drawdown = go.Figure()
                fig_drawdown.add_trace(
                    go.Scatter(y=drawdown, fill='tozeroy', name='Drawdown', line=dict(color='red'))
                )
                fig_drawdown.update_layout(title='Portfolio Drawdown', yaxis_title='Drawdown %')
            else:
                fig_drawdown = {}
            
            # Trades chart
            if 'trades' in self.engine.backtest_results:
                trades = self.engine.backtest_results['trades']
                if trades:
                    trades_df = pd.DataFrame(trades)
                    trades_df['date'] = pd.to_datetime(trades_df['date'])
                    
                    fig_trades = go.Figure()
                    
                    # Separate buy and sell trades
                    buys = trades_df[trades_df['type'] == 'buy']
                    sells = trades_df[trades_df['type'] == 'sell']
                    
                    fig_trades.add_trace(
                        go.Scatter(x=buys['date'], y=buys['price'], mode='markers', 
                                  name='Buy', marker=dict(symbol='triangle-up', size=10, color='green'))
                    )
                    fig_trades.add_trace(
                        go.Scatter(x=sells['date'], y=sells['price'], mode='markers',
                                  name='Sell', marker=dict(symbol='triangle-down', size=10, color='red'))
                    )
                    
                    fig_trades.update_layout(title='Trading Activity Over Time', hovermode='x')
                else:
                    fig_trades = {}
            else:
                fig_trades = {}
            
            return fig_portfolio, fig_returns, fig_signals, fig_heatmap, fig_drawdown, fig_trades
    
    def run(self, debug=False, port=8050):
        """Run the dashboard"""
        logger.info(f"Starting dashboard on http://localhost:{port}")
        self.app.run_server(debug=debug, port=port)


# Example usage
if __name__ == '__main__':
    dashboard = Dashboard()
    dashboard.run(debug=True)
