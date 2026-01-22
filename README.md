# Numerai Tournament

Systematic approach to the Numerai tournament using the v5.2 dataset.

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Download data
python scripts/download_data.py

# Train baseline model
python scripts/train.py --config configs/baseline.yaml

# Evaluate
python scripts/evaluate.py --model models/baseline.pkl

# Submit
python scripts/submit.py --model models/baseline.pkl
```

## Project Structure

```
numerai/
├── configs/           # Model and experiment configurations
├── data/              # Downloaded datasets (gitignored)
├── experiments/       # Experiment logs and results
├── models/            # Trained model artifacts (gitignored)
├── notebooks/         # Exploration and analysis
├── scripts/           # Entry points
├── src/               # Core library
│   ├── data/          # Data loading and processing
│   ├── features/      # Feature engineering
│   ├── models/        # Model implementations
│   ├── evaluation/    # Metrics and validation
│   └── utils/         # Shared utilities
├── tests/             # Unit tests
├── plan.md            # Current strategy and roadmap
└── rules.md           # Best practices and constraints
```

## Key Commands

```bash
# Run experiments
python scripts/experiment.py --config configs/exp_001.yaml

# Hyperparameter search
python scripts/hparam_search.py --config configs/search_lgbm.yaml

# Walk-forward backtest
python scripts/backtest.py --model models/best.pkl --start-era 500
```

## Dataset (v5.2)

- **Features**: 2,748 total (186 new in v5.2)
- **Targets**: Main + Ender (20D/60D) + Jasper (20D/60D)
- **Format**: int8 parquet files

## Metrics

- **MMC** (Meta Model Contribution): Primary payout metric
- **CORR**: Numerai-specific rank correlation
- **Sharpe**: Risk-adjusted returns
- **Max Drawdown**: Worst peak-to-trough decline
