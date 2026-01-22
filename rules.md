# Numerai Competition Rules & Best Practices

## Core Principles

### 1. Never Cheat Yourself
The goal is to build models that work in production, not models that look good on validation.

**Violations to avoid:**
- Looking at test era targets before making predictions
- Tuning hyperparameters on validation without proper cross-validation
- Feature engineering using future information
- Cherry-picking validation eras that look good
- Ignoring poor-performing eras in analysis

---

## Data Handling Rules

### Rule 1: Respect the Temporal Structure
```
Training data ──────────────────────────────►
                    │ embargo │ Validation ───►
                    └─4 eras──┘
```
- **ALWAYS** maintain 4-era embargo between train and validation
- **NEVER** train on data that overlaps with validation targets (20-day forward window)
- **NEVER** use validation data statistics in training preprocessing

### Rule 2: Era-Wise Everything
- Evaluate metrics per era, then aggregate
- Don't compute global metrics that ignore era boundaries
- Each era is an independent sample; treat it as such

### Rule 3: Point-in-Time Features Only
- All features must be known at prediction time
- No future-leaking transformations (e.g., using validation era statistics)
- When in doubt, ask: "Would I have this information on Tuesday when submitting?"

---

## Experimentation Rules

### Rule 4: One Variable at a Time
- Change one thing per experiment
- Document the change clearly
- Compare against a fixed baseline

### Rule 5: Log Everything
Every experiment must record:
```yaml
experiment:
  id: unique-id
  timestamp: YYYY-MM-DD HH:MM
  hypothesis: "What I expect to happen"
  change: "What I modified"
  baseline: "What I'm comparing against"

results:
  validation_corr_mean: X.XXX
  validation_corr_std: X.XXX
  validation_mmc_mean: X.XXX
  validation_mmc_std: X.XXX
  sharpe: X.XX
  max_drawdown: X.XX%

analysis:
  conclusion: "What I learned"
  next_steps: "What to try next"
```

### Rule 6: Reproducibility
- Set random seeds explicitly
- Version control all code
- Save model artifacts with training config
- Record library versions

---

## Model Development Rules

### Rule 7: Start Simple, Earn Complexity
1. Start with the simplest model that could work
2. Only add complexity when you have evidence it helps
3. Complexity cost: harder to debug, slower to iterate, more ways to overfit

**Progression:**
```
Linear model → Shallow tree → Deep tree → Ensemble → Neural net
```

### Rule 8: Validation Before Innovation
- Establish a solid baseline before trying novel ideas
- Novel doesn't mean better; verify with proper validation
- Most "innovative" ideas fail; budget time accordingly

### Rule 9: Optimize for the Right Metric
- **MMC is the payout metric** - optimize for this primarily
- CORR is useful for sanity checking but doesn't pay out directly
- Track both, but make decisions based on MMC

### Rule 10: Respect Uncertainty
- A model with 0.003 MMC ± 0.005 is not better than 0.002 MMC ± 0.001
- Stability matters more than peak performance
- Report confidence intervals, not just means

---

## Feature Engineering Rules

### Rule 11: Feature Stability Over Feature Strength
- A feature that works consistently is better than one with high but variable importance
- Track feature importance drift across eras
- Be suspicious of features that suddenly become important

### Rule 12: Avoid Feature Leakage
- No target-derived features
- No features computed using future data
- No features that implicitly encode era information

### Rule 13: Respect Feature Neutralization
- Understand which features you're exposed to
- High exposure = high risk of drawdown
- Neutralization is a tool, not a requirement; use it deliberately

---

## Evaluation Rules

### Rule 14: Walk-Forward Validation
```python
# CORRECT
for test_era in validation_eras:
    train = data[data.era < test_era - embargo]
    model.fit(train)
    predictions[test_era] = model.predict(test_era)

# WRONG
model.fit(train_data)
predictions = model.predict(all_validation)  # Single model, all at once
```

### Rule 15: Multiple Validation Windows
- Don't trust results from a single validation period
- Test across different market regimes
- Report worst-case, not average-case

### Rule 16: Out-of-Sample is Sacred
- Never touch live data for model selection
- Validation is for comparing models
- Live is for final sanity check only

---

## Submission Rules

### Rule 17: Sanity Check Every Submission
Before submitting, verify:
- [ ] Predictions are between 0 and 1
- [ ] No NaN or infinite values
- [ ] Distribution is reasonable (not all 0.5)
- [ ] File format matches specification
- [ ] Correct number of rows

### Rule 18: Track Live Performance
- Compare live vs validation
- Detect model degradation early
- Don't panic on single-era underperformance

---

## Anti-Patterns to Avoid

### The Overfitter
❌ "My validation CORR is 0.05!"
- Probably overfit to validation era structure
- Check per-era variance; it's likely huge

### The Complexity Chaser
❌ "I'm using a 50-layer transformer with attention over eras"
- Complexity for its own sake
- Likely to overfit, hard to debug

### The Cherry Picker
❌ "If I exclude the bad eras, my model looks great"
- Bad eras are where you learn the most
- The market doesn't let you skip difficult periods

### The Metric Gamer
❌ "I optimized directly for the correlation metric"
- Gaming the metric ≠ finding alpha
- Often leads to unstable models

### The Frequency Trader
❌ "I retrain every day with the latest data"
- More retraining ≠ better
- Risk of overfitting to recent eras

---

## Innovation Guidelines

### How to Generate Good Ideas
1. **Read the forum**: The community shares valuable insights
2. **Study the benchmark models**: Understand what works
3. **Question assumptions**: Why does everyone use LightGBM?
4. **Cross-pollinate**: Techniques from other domains may apply

### How to Test Ideas Efficiently
1. Start with a small-scale test (subset of features/eras)
2. If promising, scale up gradually
3. If not promising after fair test, kill quickly
4. Document failures; they're valuable

### What Makes a Good Experiment
- Clear hypothesis
- Measurable outcome
- Reasonable scope (testable in <1 day)
- Comparable to baseline

---

## Process Checklist

### Before Starting Work
- [ ] What am I trying to learn?
- [ ] How will I measure success?
- [ ] What's my baseline?

### During Work
- [ ] Am I logging everything?
- [ ] Am I following temporal rules?
- [ ] Am I introducing any leakage?

### After Work
- [ ] What did I learn?
- [ ] Is this an improvement?
- [ ] What's the next experiment?

---

## Remember

> "All models are wrong, but some are useful." - George Box

The goal is not a perfect model. The goal is a **useful** model that:
1. Makes money in expectation (positive MMC)
2. Does so consistently (low variance)
3. Doesn't blow up (bounded drawdown)

Iterate quickly, fail cheaply, learn constantly.
