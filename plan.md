# Numerai Competition Plan

## Objective
Build a robust, innovative model for the Numerai tournament that achieves strong MMC (Meta Model Contribution) scores while maintaining consistency across market regimes.

---

## Phase 1: Foundation (Week 1)

### 1.1 Environment Setup
- [ ] Set up Python environment with dependencies (lightgbm, xgboost, catboost, pytorch, numerapi, pandas, polars)
- [ ] Download v5.2 dataset using numerapi
- [ ] Create project structure with proper separation of concerns
- [ ] Set up experiment tracking (MLflow or Weights & Biases)

### 1.2 Data Exploration
- [ ] Analyze feature distributions across eras
- [ ] Understand target distributions (main + auxiliary targets: Ender, Jasper 20D/60D)
- [ ] Map feature groups from features.json
- [ ] Identify feature stability across time periods
- [ ] Profile memory requirements for different feature sets (small/medium/large)

### 1.3 Baseline Model
- [ ] Implement hello_numerai.ipynb equivalent locally
- [ ] Train LightGBM with conservative parameters on medium feature set
- [ ] Establish baseline CORR and MMC on validation data
- [ ] Validate proper era-wise evaluation with 4-era embargo

**Deliverable**: Baseline model with documented validation scores

---

## Phase 2: Systematic Experimentation (Weeks 2-4)

### 2.1 Feature Engineering Experiments
| Experiment | Hypothesis | Metric |
|------------|------------|--------|
| Feature selection via stability | Stable features generalize better | Validation CORR std |
| Era-stratified feature importance | Era-specific features hurt generalization | Cross-era CORR |
| Feature interaction terms | Non-linear combinations capture regime changes | MMC improvement |
| Dimensionality reduction (PCA/UMAP) | Compressed features reduce noise | CORR + train time |

### 2.2 Model Architecture Experiments
| Experiment | Hypothesis | Metric |
|------------|------------|--------|
| LightGBM depth sweep | Optimal complexity exists | Validation CORR |
| XGBoost comparison | Different boosting may capture different patterns | MMC |
| CatBoost with ordered boosting | Better for sequential data | Era-wise stability |
| Neural network baseline | Deep learning may find non-linear patterns | MMC |
| Ensemble of tree methods | Diversity improves robustness | Sharpe ratio |

### 2.3 Target Experiments
| Experiment | Hypothesis | Metric |
|------------|------------|--------|
| Single target (main) | Simple baseline | CORR |
| Multi-target ensemble | Different targets capture different alpha | MMC |
| Target weighting optimization | Some targets more predictive | Weighted MMC |
| Auxiliary target as features | Past target patterns are predictive | CORR lift |

### 2.4 Regularization Experiments
| Experiment | Hypothesis | Metric |
|------------|------------|--------|
| Feature neutralization levels | Optimal neutralization exists | Feature-neutral CORR |
| Dropout in neural nets | Prevents overfitting to eras | Validation stability |
| Early stopping strategies | Prevents train-era overfitting | Max drawdown |

**Deliverable**: Experiment log with ranked approaches by MMC and stability

---

## Phase 3: Advanced Techniques (Weeks 5-7)

### 3.1 Novel Approaches to Explore
1. **Era-Aware Architectures**
   - Era embedding layers in neural networks
   - Regime detection + model switching
   - Online learning with era streams

2. **Meta-Learning**
   - MAML-style adaptation to new eras
   - Learn-to-learn across market regimes

3. **Uncertainty Quantification**
   - Conformal prediction intervals
   - Ensemble disagreement as confidence
   - Risk-aware prediction scaling

4. **Feature Attribution**
   - SHAP values per era
   - Track feature importance drift
   - Automatic feature sunset

5. **Adversarial Robustness**
   - Train against adversarial eras
   - Domain adaptation techniques

### 3.2 Backtesting Framework
Build proper walk-forward validation:
```
For each test_era in validation_eras:
    train_eras = all eras before (test_era - embargo)
    train model on train_eras
    predict on test_era
    record metrics
```

Metrics to track:
- Per-era CORR and MMC
- Rolling 20-era Sharpe
- Maximum drawdown
- Feature exposure over time
- Correlation with benchmark models

**Deliverable**: Ranked model candidates with walk-forward statistics

---

## Phase 4: Production Pipeline (Week 8)

### 4.1 Model Selection
- Select top 2-3 models based on:
  - Mean MMC (primary)
  - Sharpe ratio of MMC (consistency)
  - Maximum drawdown (risk)
  - Computational efficiency

### 4.2 Submission Pipeline
- [ ] Automated daily data download
- [ ] Prediction generation
- [ ] Sanity checks (distribution, nulls, outliers)
- [ ] Submission via numerapi
- [ ] Logging and alerting

### 4.3 Monitoring
- Track live vs validation performance
- Detect model degradation
- Automatic retraining triggers

**Deliverable**: Production-ready submission pipeline

---

## Phase 5: Continuous Improvement (Ongoing)

### Weekly Cycle
1. **Monday**: Review weekend scores, analyze errors
2. **Tuesday-Thursday**: Run experiments from backlog
3. **Friday**: Select best model for submission
4. **Weekend**: Research new techniques

### Monthly Cycle
1. Retrain models with new validation data
2. Review feature stability
3. Evaluate new Numerai dataset releases
4. Community research review (forum, Discord)

---

## Success Metrics

| Metric | Target | Current |
|--------|--------|---------|
| Validation MMC Mean | > 0.005 | TBD |
| Validation MMC Sharpe | > 0.5 | TBD |
| Max Drawdown | < 15% | TBD |
| Live MMC (20-round avg) | Top 25% | TBD |

---

## Resource Requirements

### Compute
- **Minimum viable**: Local laptop (M1/M2 Mac or similar)
  - Can handle medium feature set
  - ~1-2 hours per model training
  - Limits: Large feature set, hyperparameter sweeps

- **Recommended**: Cloud GPU (V100/A100) or high-memory instance
  - Full feature set exploration
  - Parallel hyperparameter optimization
  - Neural network experiments

- **Ideal**: H100 or TPU access
  - Large-scale neural architecture search
  - Ensemble training at scale
  - Real-time experimentation

### Time Budget
- Phase 1: 10-15 hours
- Phase 2: 30-40 hours
- Phase 3: 20-30 hours
- Phase 4: 10-15 hours
- Ongoing: 5-10 hours/week

---

## Current Questions for You

1. **Compute**: What hardware do you have available? Local laptop specs? Cloud budget?
2. **Time commitment**: How much time per week can you dedicate?
3. **Risk tolerance**: Are you planning to stake NMR? How much?
4. **Prior experience**: Any specific ML techniques you want to explore or avoid?
5. **Submission frequency**: Daily submissions or start with weekly?

---

## Experiment Backlog

Priority queue of ideas to test (updated as we learn):

| Priority | Idea | Effort | Expected Impact |
|----------|------|--------|-----------------|
| P0 | Baseline LightGBM | Low | Foundation |
| P0 | Proper validation setup | Low | Foundation |
| P1 | Multi-target ensemble | Medium | High |
| P1 | Feature stability filtering | Medium | Medium |
| P2 | Neural network baseline | High | Unknown |
| P2 | Era embeddings | High | Unknown |
| P3 | Meta-learning | Very High | Potentially High |
