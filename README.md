## Move Over Moody's

A linear, auditable corporate credit-rating classifier. You enter raw financial-statement figures (Balance Sheet, P&L, Cash Flow); the app derives the ratios and predicts a rating band, no ticker lookup, no black box.

Live app: _not yet deployed_

### What it does

- Predicts one of 4 rating bands (Investment Grade / Low Investment-Upper Speculative / Speculative Grade / High Risk Approaching Default) from 20 engineered financial ratios (profitability, leverage, liquidity, cash flow, efficiency, Altman Z, plus 3 interaction terms)
- Reuses the actual trained model artifacts (v1.01, `LogisticRegression`, `class_weight='balanced'`) from the classifier behind [Move Over Moody's, My Python Script Has Opinions](https://danielvjohnston.medium.com); this app doesn't retrain or modify them
- Flags its own low-confidence predictions (top-class probability below 51%) instead of guessing with false confidence
- Shows every computed ratio in an expander, so a rating traces back to the raw numbers you entered, not a black box

### Stack

| Layer | Tool |
|---|---|
| Frontend | Streamlit |
| Model | scikit-learn (multinomial `LogisticRegression`) |
| Feature engineering | pandas / numpy |

### Data source
You supply the raw financial-statement figures directly (18 fields across Balance Sheet, P&L, and Cash Flow), the same figures a company discloses in its public SEC filings. The model itself was trained on 2,727 public company-period observations, labeled against a real ratings-agency credit-spread crosswalk (Fitch/S&P bands), not a hardcoded rule.

### Notes
This is a modeling/exploration tool, not a production financial product. All ratings are based solely on the public financial-statement figures you enter; no inference of wrongdoing should be drawn from any output, and nothing here is investment advice.
