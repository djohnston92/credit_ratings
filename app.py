import os
import numpy as np
import pandas as pd
import joblib
import streamlit as st

# ── Model artifacts (v1.01, copied into ./model/ 2026-08-07 so the repo is ──
# self-contained for Streamlit Cloud, which has no access to the machine's
# filesystem — source of truth for the trained model itself remains
# /home/dad/Documents/AI_ML/ml_production/ML_CREDIT_SCORE/Stage/1.01/) ───────
MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model")

@st.cache_resource
def load_model():
    clf = joblib.load(f"{MODEL_DIR}/credit_rating_model_ttm.pkl")
    label_encoder = joblib.load(f"{MODEL_DIR}/credit_rating_label_encoder.pkl")
    mappings = joblib.load(f"{MODEL_DIR}/credit_rating_mappings.pkl")
    return clf, label_encoder, mappings["feature_cols"]


# ── Feature engineering — identical logic to model.py / predictor postgres.py ─
def engineer_financial_ratios(row: dict) -> dict:
    df = pd.DataFrame([row])

    df['equity_safe']       = df['equity'].where(df['equity'] > 0, np.nan)
    df['liabilities_safe']  = df['liabilities'].replace(0, np.nan)
    df['totalrev_safe']     = df['totalrev'].replace(0, np.nan)
    df['assets_safe']       = df['assets'].replace(0, np.nan)
    df['longtermdebt_safe'] = df['longtermdebt'].replace(0, np.nan)
    df['payables_safe']     = df['payables'].replace(0, np.nan)
    df['ebitda_safe']       = df['ebitda'].replace(0, np.nan)

    df["Operating_Cash_Flow_Ratio"] = df["operatingcash"] / df["liabilities_safe"]

    # Profitability
    df["ebitda_margin"]    = df["ebitda_safe"]             / df["totalrev_safe"]
    df["net_margin"]       = df["net_income_common_stock"] / df["totalrev_safe"]
    df["roa"]              = df["net_income_common_stock"] / df["assets_safe"]
    df["roe"]              = df["net_income_common_stock"] / df["equity_safe"]
    df["operating_margin"] = df["operating_income"]        / df["totalrev_safe"]

    # Leverage
    df["debt_to_equity"] = df["longtermdebt"] / df["equity_safe"]
    df["debt_to_assets"] = df["longtermdebt"] / df["assets_safe"]
    df["leverage_ratio"] = df["liabilities"]  / df["equity_safe"]

    # Liquidity
    df["current_ratio"]        = (df["receivables"] + df["inventory"] + df["cash"]) / df["payables_safe"]
    df["workingcapital_ratio"] = df["workingcapital"] / df["assets_safe"]
    df["cash_ratio"]           = df["cash"] / df["liabilities_safe"]

    # Cash flow
    df["ocf_to_debt"] = df["operatingcash"] / df["longtermdebt_safe"]
    df["fcf_margin"]  = df["freecashflow"]  / df["totalrev_safe"]

    # Efficiency
    df["receivables_turnover"] = df["totalrev"] / df["receivables"]
    df["inventory_turnover"]   = df["cogs"]     / df["inventory"]
    df["asset_turnover"]       = df["totalrev"] / df["assets_safe"]

    # Interaction terms
    df["cash_x_wcap"]  = df["cash_ratio"]                * df["workingcapital_ratio"]
    df["ocf_x_debt"]   = df["Operating_Cash_Flow_Ratio"] * df["debt_to_assets"]
    df["margin_x_roa"] = df["operating_margin"]           * df["roa"]

    # Altman Z
    A = df["workingcapital"]   / df["assets_safe"]
    B = df["retainedearnings"] / df["assets_safe"]
    C = df["ebit"]             / df["assets_safe"]
    D = df["equity_safe"]      / df["liabilities_safe"]
    E = df["totalrev"]         / df["assets_safe"]
    df["altman_z"] = (1.2 * A + 1.4 * B + 3.3 * C + 0.6 * D + 1.0 * E).fillna(0)

    return df.iloc[0].to_dict()


DISCLAIMER = (
    "All ratings produced by this model are based solely on publicly "
    "available financial-statement figures you enter below. This is not "
    "investment advice, and no inference of wrongdoing should be drawn from "
    "any output. The model is a linear classifier trained on public "
    "financial-statement ratios — see [Move Over Moody's, My Python Script "
    "Has Opinions](https://medium.com/@daniel.v.johnston/move-over-moodys-my-python-script-has-opinions-02b21c3c4cd2) "
    "for the full methodology."
)

CONFIDENCE_THRESHOLD = 0.51  # matches predictor postgres.py's gut-check flag

# ── Input schema — only the 18 raw fields the model actually consumes ────────
# (9 more raw fields were originally scoped for this app — grossprofitalter,
# opex, interest_expense, investingcash, endcash, issuedebt, repaydebt,
# netppe, shareissued — but engineer_financial_ratios() never uses them, so
# they're left out per the 2026-08-01 decision. See Credit Rating Model.md.)
ASSET_FIELDS = [
    ("assets",      "Total Assets"),
    ("cash",        "Cash & Equivalents"),
    ("receivables", "Receivables"),
    ("inventory",   "Inventory"),
]
LIABILITIES_EQUITY_FIELDS = [
    ("liabilities",      "Total Liabilities"),
    ("payables",         "Payables"),
    ("longtermdebt",     "Long-Term Debt"),
    ("equity",           "Shareholders' Equity"),
    ("retainedearnings", "Retained Earnings"),
]
BALANCE_SHEET_FIELDS = ASSET_FIELDS + LIABILITIES_EQUITY_FIELDS
PL_FIELDS = [
    ("totalrev",               "Total Revenue"),
    ("cogs",                   "Cost of Goods Sold"),
    ("operating_income",       "Operating Income"),
    ("net_income_common_stock","Net Income (Common Stock)"),
    ("ebit",                   "EBIT"),
    ("ebitda",                 "EBITDA"),
]
CASH_FLOW_FIELDS = [
    ("operatingcash",  "Operating Cash Flow"),
    ("workingcapital", "Working Capital"),
    ("freecashflow",   "Free Cash Flow"),
]

RAW_FIELDS = BALANCE_SHEET_FIELDS + PL_FIELDS + CASH_FLOW_FIELDS


# ── App ────────────────────────────────────────────────────────────────────
st.set_page_config(page_title="Move Over Moody's", page_icon="📄", layout="centered")
st.title("Move Over Moody's")
st.info(DISCLAIMER)
@st.dialog("Data Dictionary")
def show_data_dictionary():
    st.markdown("#### Raw values (the 18 inputs you enter)")

    st.markdown("**Balance Sheet — Assets**")
    st.markdown("""
    | Field | Definition |
    |---|---|
    | Total Assets | Everything the company owns |
    | Cash & Equivalents | Cash and highly liquid short-term instruments |
    | Receivables | Money owed to the company by customers |
    | Inventory | Unsold goods/materials on hand |
    """)

    st.markdown("**Balance Sheet — Liabilities & Equity**")
    st.markdown("""
    | Field | Definition |
    |---|---|
    | Total Liabilities | Everything the company owes |
    | Payables | Money owed to suppliers |
    | Long-Term Debt | Debt due beyond one year |
    | Shareholders' Equity | Assets minus liabilities; the owners' stake |
    | Retained Earnings | Cumulative profit kept in the business rather than paid out as dividends |
    """)

    st.markdown("**Income Statement (P&L)**")
    st.markdown("""
    | Field | Definition |
    |---|---|
    | Total Revenue | Total sales/income generated |
    | Cost of Goods Sold | Direct cost of producing what was sold |
    | Operating Income | Profit from core operations, before interest/taxes |
    | Net Income (Common Stock) | Bottom-line profit attributable to common shareholders |
    | EBIT | Earnings Before Interest and Taxes |
    | EBITDA | Earnings Before Interest, Taxes, Depreciation, and Amortization |
    """)

    st.markdown("**Cash Flow**")
    st.markdown("""
    | Field | Definition |
    |---|---|
    | Operating Cash Flow | Cash generated from core business operations |
    | Working Capital | Current assets minus current liabilities — short-term liquidity cushion |
    | Free Cash Flow | Operating cash flow minus capital expenditures |
    """)

    st.divider()
    st.markdown("#### Calculated ratios (the 20 that actually feed the model)")

    st.markdown("**Profitability**")
    st.markdown("""
    | Ratio | Formula | Meaning |
    |---|---|---|
    | `ebitda_margin` | EBITDA / Revenue | Share of revenue that becomes EBITDA |
    | `net_margin` | Net Income / Revenue | Share of revenue that becomes bottom-line profit |
    | `roa` | Net Income / Assets | Profit per dollar of assets |
    | `roe` | Net Income / Equity | Profit per dollar of owner equity |
    | `operating_margin` | Operating Income / Revenue | Core-operations profitability before interest/taxes |
    """)

    st.markdown("**Leverage**")
    st.markdown("""
    | Ratio | Formula | Meaning |
    |---|---|---|
    | `debt_to_equity` | Long-Term Debt / Equity | Debt vs. owner-funded capital |
    | `debt_to_assets` | Long-Term Debt / Assets | Share of assets financed by long-term debt |
    | `leverage_ratio` | Total Liabilities / Equity | All obligations vs. equity — broader than debt_to_equity |
    """)

    st.markdown("**Liquidity**")
    st.markdown("""
    | Ratio | Formula | Meaning |
    |---|---|---|
    | `current_ratio` | (Receivables + Inventory + Cash) / Payables | Ability to cover payables with near-term assets (a variant of the classic current ratio) |
    | `workingcapital_ratio` | Working Capital / Assets | Liquidity cushion, scaled by company size |
    | `cash_ratio` | Cash / Total Liabilities | Most conservative liquidity measure — cash alone vs. all obligations |
    """)

    st.markdown("**Cash Flow**")
    st.markdown("""
    | Ratio | Formula | Meaning |
    |---|---|---|
    | `ocf_to_debt` | Operating Cash Flow / Long-Term Debt | How many times over OCF could retire long-term debt |
    | `fcf_margin` | Free Cash Flow / Revenue | Free cash generated per revenue dollar |
    """)

    st.markdown("**Efficiency**")
    st.markdown("""
    | Ratio | Formula | Meaning |
    |---|---|---|
    | `receivables_turnover` | Revenue / Receivables | How fast receivables convert to sales |
    | `inventory_turnover` | COGS / Inventory | How many times inventory turns over |
    | `asset_turnover` | Revenue / Assets | How efficiently assets generate revenue |
    """)

    st.markdown("**Interaction terms**")
    st.markdown("""
    | Ratio | Formula | Meaning |
    |---|---|---|
    | `cash_x_wcap` | cash_ratio × workingcapital_ratio | Combined liquidity signal |
    | `ocf_x_debt` | (Operating Cash Flow / Total Liabilities) × debt_to_assets | Combined cash-generation-vs-leverage signal |
    | `margin_x_roa` | operating_margin × roa | Combined profitability signal |
    """)

    st.markdown("**Composite**")
    st.markdown("""
    | Ratio | Formula | Meaning |
    |---|---|---|
    | `altman_z` | 1.2×(WC/Assets) + 1.4×(RE/Assets) + 3.3×(EBIT/Assets) + 0.6×(Equity/Liabilities) + 1.0×(Rev/Assets) | Classic bankruptcy-prediction score — above ~2.99 "safe," 1.5-2.99 "grey zone," below 1.5 "distress" |
    """)

@st.dialog("Project Brief")
def show_project_brief():
    st.markdown("""
A linear, auditable corporate credit-rating classifier. You enter raw financial-statement figures (Balance Sheet, P&L, Cash Flow); the app derives the ratios and predicts a rating band — no ticker lookup, no black box.

**What it does**
- Predicts one of 4 rating bands (Investment Grade / Low Investment-Upper Speculative / Speculative Grade / High Risk Approaching Default) from 20 engineered financial ratios
- Reuses the actual trained model artifacts (v1.01, `LogisticRegression`, `class_weight='balanced'`) from the classifier behind *Move Over Moody's, My Python Script Has Opinions* — this app doesn't retrain or modify them
- Flags its own low-confidence predictions (top-class probability below 51%) instead of guessing with false confidence
- Shows every computed ratio in an expander, so a rating traces back to the raw numbers you entered, not a black box

**Data source**
The model was trained on 2,727 public company-period observations, labeled against a real ratings-agency credit-spread crosswalk (Fitch/S&P bands), not a hardcoded rule. You supply the same kind of figures a company discloses in its public SEC filings.

**What it isn't**
A modeling/exploration tool, not a production financial product. See the disclaimer above for the legal scope.
""")

@st.dialog("How to Guide")
def show_guide():
    st.markdown("""
Enter a company's raw Balance Sheet, P&L, and Cash Flow figures below, then click **Get Rating** to see its predicted rating band, confidence, and every computed ratio behind the call.
    """)

@st.dialog("Versions")
def show_versions():
    st.markdown("""
    | Version Number | Changes |
    |---|---|
    | `1.0` | Release Version |
    """)
col1, col2, col3, col4 = st.columns(4)
with col1:
    if st.button("📖 Data Dictionary", use_container_width=True):
        show_data_dictionary()
with col2:
    if st.button("Project Brief", use_container_width=True):
        show_project_brief()
with col3:
    if st.button("How to Guide", use_container_width=True):
        show_guide()
with col4:
    if st.button("Versions", use_container_width=True):
        show_versions()











with st.form("financials_form"):
    st.subheader("Balance Sheet")
    assets_col, le_col = st.columns(2)
    values = {}

    assets_col.markdown("**Assets**")
    for key, label in ASSET_FIELDS:
        values[key] = assets_col.number_input(label, value=0.0, step=1000.0, format="%.2f", key=key)

    le_col.markdown("**Liabilities & Equity**")
    for key, label in LIABILITIES_EQUITY_FIELDS:
        values[key] = le_col.number_input(label, value=0.0, step=1000.0, format="%.2f", key=key)

    st.subheader("Income Statement (P&L)")
    pl_cols = st.columns(2)
    for i, (key, label) in enumerate(PL_FIELDS):
        values[key] = pl_cols[i % 2].number_input(label, value=0.0, step=1000.0, format="%.2f", key=key)

    st.subheader("Cash Flow")
    cf_cols = st.columns(2)
    for i, (key, label) in enumerate(CASH_FLOW_FIELDS):
        values[key] = cf_cols[i % 2].number_input(label, value=0.0, step=1000.0, format="%.2f", key=key)

    submitted = st.form_submit_button("Get Rating")

if submitted:
    clf, label_encoder, feature_cols = load_model()

    engineered = engineer_financial_ratios(values)
    row = pd.DataFrame([{col: engineered.get(col, 0.0) for col in feature_cols}])
    row = row.replace([np.inf, -np.inf], np.nan).fillna(0)

    pred_encoded = clf.predict(row)[0]
    predicted_label = label_encoder.inverse_transform([pred_encoded])[0]
    proba = clf.predict_proba(row)[0]
    max_prob = proba.max()

    st.divider()
    st.subheader(f"Predicted Rating: {predicted_label}")

    if max_prob < CONFIDENCE_THRESHOLD:
        st.warning(
            f"Low-confidence prediction — top class probability is only "
            f"{max_prob:.0%}. Treat this call as a gut-check, not a firm rating."
        )
    else:
        st.success(f"Confidence: {max_prob:.0%}")

    proba_df = pd.DataFrame({
        "Rating band": label_encoder.classes_,
        "Probability": proba,
    }).sort_values("Probability", ascending=False)
    st.bar_chart(proba_df.set_index("Rating band"))

    with st.expander("Show computed ratios (no black box)"):
        ratio_df = pd.DataFrame({
            "Ratio": feature_cols,
            "Value": [engineered.get(c, 0.0) for c in feature_cols],
        })
        st.dataframe(ratio_df, hide_index=True, use_container_width=True)
