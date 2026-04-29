# 🚀 Getting Started with AI Stock Bot

## Quick Start (3 Steps)

### 1️⃣ Open in VS Code
```bash
code /workspaces/ai
# or just open the folder if already in VS Code
```

### 2️⃣ Run the Trading Pipeline
Press `F5` or go to **Run → Run Without Debugging**
- Select "🚀 Run Full Pipeline"
- Watch it execute in the integrated terminal

### 3️⃣ View the Dashboard
Open terminal and run:
```bash
python dashboard.py
```
Then visit: http://localhost:8050

---

## 🎮 VS Code Features Configured

### Run Configurations (F5)
- **🚀 Run Full Pipeline** - Executes complete trading system
- **📊 Run Dashboard** - Launches real-time monitoring dashboard
- **🔍 Debug Mode** - Debug with full introspection
- **Python: Current File** - Run any Python file

### Tasks (Ctrl+Shift+B)
- **📦 Install Dependencies** - Sets up all packages
- **🚀 Run Full Pipeline** - Execute from tasks menu
- **📊 Run Dashboard** - Launch dashboard
- **🧪 Test Data Fetcher** - Quick test of data fetching
- **🧠 Test Feature Engineering** - Test feature creation
- **✨ Format Code** - Auto-format with Black

### Extensions Recommended
- Python (ms-python.python) ✓ Installed by default
- Pylance (ms-python.vscode-pylance) - Advanced type checking
- Black Formatter - Auto formatting
- Jupyter - Notebook support
- GitHub Copilot - AI code completion

---

## 📝 File Structure

```
/workspaces/ai/
├── main.py                 # 🎯 Entry point - Run this
├── config.py              # ⚙️ All settings here
├── data_fetcher.py        # 📊 Fetches market data
├── feature_engineering.py # 🛠️ Creates 100+ features
├── models.py              # 🧠 ML ensemble (XGBoost/LightGBM/NN)
├── backtester.py          # ⏮️ Realistic backtesting
├── risk_manager.py        # 🛡️ Portfolio optimization
├── continuous_learning.py # 🔄 Auto-retraining
├── dashboard.py           # 📈 Real-time monitoring
├── requirements.txt       # 📦 All dependencies
├── .env.example          # 🔑 API keys template
└── .vscode/              # VS Code configs
    ├── launch.json       # Run configurations
    ├── tasks.json        # Build tasks
    ├── settings.json     # Python settings
    └── extensions.json   # Recommended extensions
```

---

## 🎯 Quick Commands

### Run Full Pipeline
**Option 1: Press F5**
- Select "🚀 Run Full Pipeline"

**Option 2: Terminal**
```bash
python main.py
```

**Option 3: VS Code Tasks (Ctrl+Shift+B)**
- Select "🚀 Run Full Pipeline"

### Run Dashboard
```bash
python dashboard.py
# Visit http://localhost:8050
```

### Test Individual Components
```bash
# Test data fetching
python -c "from data_fetcher import DataFetcher; print('✓ Data fetcher working')"

# Test feature engineering
python -c "from feature_engineering import FeatureEngineer; print('✓ Feature engineer working')"

# Test models
python -c "from models import MLModels; print('✓ Models loaded')"
```

---

## 🔧 Configuration

### Edit Settings (Most Important)
Open `config.py` to customize:

```python
# Change these:
SYMBOLS = ["AAPL", "MSFT", "GOOGL"]  # What to trade
INITIAL_CAPITAL = 100000             # Starting money
RISK_PER_TRADE = 0.02                # Risk per trade
LOOKBACK_DAYS = 252                  # Training data
BACKTEST_START_DATE = "2020-01-01"   # Backtest period
BACKTEST_END_DATE = "2024-12-31"
```

### API Keys (Optional)
1. Copy `.env.example` → `.env`
2. Fill in your free API keys (optional)
3. Leave empty to use defaults

---

## 📊 Expected Output

When you run the pipeline, you'll see:

```
==================================================
STARTING FULL TRADING PIPELINE
==================================================

[1/6] Fetching market data...
✓ AAPL: 1252 rows
✓ MSFT: 1252 rows
✓ GOOGL: 1252 rows

[2/6] Engineering features...
✓ AAPL: 127 features created
✓ MSFT: 127 features created
✓ GOOGL: 127 features created

[3/6] Training ensemble models...
XGBoost - RMSE: 0.0234, R²: 0.8234
LightGBM - RMSE: 0.0221, R²: 0.8412
Neural Network - RMSE: 0.0228, R²: 0.8301

[4/6] Generating trading signals...
✓ AAPL: 234 buy, 211 sell signals

[5/6] Running backtests...

Backtest Results:
  Total Return: 187.34%
  Annual Return: 25.43%
  Sharpe Ratio: 1.85
  Max Drawdown: -15.23%
  Win Rate: 58.4%
  Trades: 445

[6/6] Optimizing portfolio...

Optimal Weights (max_sharpe):
  MSFT: 35.2%
  AAPL: 28.1%
  GOOGL: 36.7%

Expected Return: 28.51%
Volatility: 15.23%
Sharpe Ratio: 1.87

==================================================
                    SUCCESS! 🚀
==================================================
```

---

## 🌐 Dashboard

After running, open the dashboard:

```bash
python dashboard.py
# Navigate to http://localhost:8050
```

You'll see:
- 📈 Portfolio performance chart
- 📊 Returns distribution
- 📍 Signal distribution by symbol
- 🔥 Correlation heatmap
- 📉 Drawdown analysis
- 💹 Trade history

---

## 🐛 Troubleshooting

**Q: Can't find Python interpreter?**
A: VS Code should auto-detect. If not:
1. Press `Ctrl+Shift+P`
2. Type "Python: Select Interpreter"
3. Choose `./.venv/bin/python`

**Q: Module not found errors?**
A: Install dependencies:
- Press `Ctrl+Shift+B`
- Select "📦 Install Dependencies"
- Or run: `pip install -r requirements.txt`

**Q: Dashboard won't open?**
A: Make sure port 8050 is free:
```bash
lsof -i :8050  # Check if in use
pkill -f dashboard  # Kill if needed
```

**Q: ImportError for tensorflow/xgboost?**
A: These may take time to install. Just wait for pip to finish.

---

## 📚 Learning Resources

### Files to Understand First
1. **config.py** - Understand all the settings
2. **data_fetcher.py** - How data is fetched
3. **feature_engineering.py** - 100+ features explained
4. **models.py** - Ensemble approach
5. **backtester.py** - How signals → profits

### Next Steps
1. ✅ Run the full pipeline once
2. ✅ View the dashboard
3. ✅ Modify `config.py` - try different symbols
4. ✅ Read through each module
5. ✅ Add your own features to `feature_engineering.py`

---

## 🚀 Next Level Features to Add

### Easy (1-2 hours)
- [ ] Add more symbols
- [ ] Try different optimization methods
- [ ] Change risk parameters
- [ ] Export results to CSV

### Medium (3-5 hours)
- [ ] Add sentiment analysis
- [ ] Implement new technical indicators
- [ ] Create custom alert system
- [ ] Add paper trading mode

### Advanced (1-2 weeks)
- [ ] Reinforcement learning agent
- [ ] Real broker integration
- [ ] Multi-asset support
- [ ] Options trading signals

---

## 💡 Pro Tips

1. **Use Ctrl+Shift+B** for quick access to tasks
2. **Press F5** to debug with breakpoints
3. **Hover over variables** to inspect values
4. **Use Python interactive** (`Alt+Shift+Enter`) to test code
5. **Check the problems panel** for any issues

---

## 📞 Need Help?

- Check the logs in the terminal
- Read file comments (lots of documentation)
- Look at the code - it's well-commented
- Modify config.py first for customization

---

**Happy trading! 📈** 🚀
