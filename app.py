import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier, plot_tree, export_text

st.set_page_config(page_title="MoodSpend AI", page_icon="💸", layout="wide")

st.title("💸 MoodSpend — Impulse-Buy Risk Predictor")
st.caption("Form 4 Mathematics (Chapter 10: Financial Management) + Decision Tree AI")

# ---------------------------------------------------------
# 1. Build & Train the Decision Tree Classifier (Cached)
# ---------------------------------------------------------
@st.cache_resource
def train_model():
    # Features:
    # price_ratio  = item_price / monthly_disposable_income
    # days_wanted  = how many days user has wanted the item
    # is_need      = 1 if Need, 0 if Want
    # delay_days   = extra days added to savings goal
    #
    # Target classes: 0 = Smart Buy, 1 = Wait 48 Hours, 2 = Impulse Risk
    rows = [
        # Smart Buy (0)
        (0.05, 14, 1, 1, 0), (0.10, 7, 1, 2, 0), (0.15, 20, 1, 4, 0),
        (0.08, 30, 0, 2, 0), (0.12, 18, 0, 3, 0), (0.20, 25, 1, 5, 0),
        (0.03, 5, 1, 1, 0), (0.18, 30, 0, 5, 0), (0.25, 40, 1, 7, 0),
        (0.07, 10, 0, 2, 0), (0.14, 21, 0, 4, 0), (0.30, 35, 1, 8, 0),
        # Wait 48 Hours (1)
        (0.28, 3, 0, 8, 1), (0.35, 5, 0, 10, 1), (0.22, 4, 0, 7, 1),
        (0.40, 10, 0, 14, 1), (0.32, 6, 0, 9, 1), (0.45, 14, 1, 16, 1),
        (0.26, 2, 0, 9, 1), (0.38, 7, 0, 12, 1), (0.50, 12, 1, 18, 1),
        (0.30, 4, 0, 11, 1), (0.42, 8, 0, 13, 1), (0.25, 3, 0, 6, 1),
        # Impulse Risk (2)
        (0.60, 0, 0, 25, 2), (0.80, 1, 0, 35, 2), (0.55, 0, 0, 22, 2),
        (0.90, 2, 0, 40, 2), (1.10, 0, 0, 55, 2), (0.70, 1, 0, 28, 2),
        (0.48, 0, 0, 20, 2), (0.85, 0, 0, 38, 2), (1.30, 2, 0, 60, 2),
        (0.65, 1, 0, 30, 2), (0.75, 0, 0, 32, 2), (1.00, 1, 0, 45, 2),
    ]
    df = pd.DataFrame(
        rows,
        columns=["price_ratio", "days_wanted", "is_need", "delay_days", "label"],
    )
    feature_names = ["price_ratio", "days_wanted", "is_need", "delay_days"]
    class_names = ["Smart Buy", "Wait 48 Hours", "Impulse Risk"]

    clf = DecisionTreeClassifier(max_depth=3, random_state=42)
    clf.fit(df[feature_names], df["label"])
    return clf, feature_names, class_names, df

clf, feature_names, class_names, train_df = train_model()

# ---------------------------------------------------------
# 2. Sidebar: User Financial Plan & Potential Purchase
# ---------------------------------------------------------
st.sidebar.header("1. Monthly Financial Plan (RM)")
income = st.sidebar.number_input("Monthly Income / Allowance (RM)", min_value=50.0, value=600.0, step=50.0)
fixed_exp = st.sidebar.number_input("Fixed Expenses (RM)", min_value=0.0, value=220.0, step=10.0)
var_exp = st.sidebar.number_input("Regular Variable Expenses (RM)", min_value=0.0, value=140.0, step=10.0)
savings_target = st.sidebar.number_input("Monthly Savings Target (RM)", min_value=10.0, value=150.0, step=10.0)
goal_total = st.sidebar.number_input("Long-Term SMART Goal (RM)", min_value=50.0, value=900.0, step=50.0)

st.sidebar.header("2. Item You Want to Buy")
item_name = st.sidebar.text_input("Item Name", value="Wireless Gaming Mouse")
item_price = st.sidebar.number_input("Item Price (RM)", min_value=1.0, value=180.0, step=5.0)
category = st.sidebar.radio("Category", ["Want (Non-essential)", "Need (Essential)"])
days_wanted = st.sidebar.slider("How many days have you wanted it?", min_value=0, max_value=60, value=1)

# ---------------------------------------------------------
# 3. Form 4 Financial Management Calculations
# ---------------------------------------------------------
total_expenses = fixed_exp + var_exp
cash_flow_before = income - total_expenses
cash_flow_after = cash_flow_before - item_price

daily_savings_rate = max(savings_target / 30.0, 0.01)
delay_days = int(round(item_price / daily_savings_rate))

months_to_goal_normal = goal_total / max(savings_target, 1.0)
months_to_goal_after = (goal_total + item_price) / max(savings_target, 1.0)

disposable = max(cash_flow_before, 1.0)
price_ratio = round(item_price / disposable, 2)
is_need = 1 if category.startswith("Need") else 0

# AI Prediction
sample = pd.DataFrame([{
    "price_ratio": price_ratio,
    "days_wanted": days_wanted,
    "is_need": is_need,
    "delay_days": delay_days,
}])
pred_class = int(clf.predict(sample)[0])
pred_label = class_names[pred_class]
probs = clf.predict_proba(sample)[0]

# ---------------------------------------------------------
# 4. Top Verdict Banner & KPI Metrics
# ---------------------------------------------------------
if pred_class == 0:
    st.success(f"### AI Verdict: {pred_label} — **{item_name}** looks safe for your budget.")
elif pred_class == 1:
    st.warning(f"### AI Verdict: {pred_label} — Pause before buying **{item_name}**.")
else:
    st.error(f"### AI Verdict: {pred_label} — Buying **{item_name}** now is likely an impulse buy.")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Cash Flow (Before)", f"RM {cash_flow_before:.2f}")
c2.metric("Cash Flow (After)", f"RM {cash_flow_after:.2f}", delta=f"-RM {item_price:.2f}")
c3.metric("Savings Goal Delay", f"{delay_days} days")
c4.metric("Price / Surplus Ratio", f"{price_ratio * 100:.0f}%")

# Warning if cash flow turns negative (deficit)
if cash_flow_after < 0:
    st.error(f"⚠️ **Deficit Alert:** This purchase creates a negative cash flow of **RM {cash_flow_after:.2f}** this month!")

st.divider()

# ---------------------------------------------------------
# 5. Charts: AI Probabilities & Goal Timeline
# ---------------------------------------------------------
col_left, col_right = st.columns(2)

with col_left:
    st.subheader("AI Prediction Confidence")
    fig_prob, ax_prob = plt.subplots(figsize=(5, 3.2))
    colors = ["#2ecc71", "#f39c12", "#e74c3c"]
    bars = ax_prob.bar(class_names, probs * 100, color=colors)
    ax_prob.set_ylim(0, 105)
    ax_prob.set_ylabel("Probability (%)")
    for bar, p in zip(bars, probs):
        ax_prob.text(bar.get_x() + bar.get_width() / 2, p * 100 + 2, f"{p*100:.1f}%", ha="center", fontweight="bold")
    st.pyplot(fig_prob)

with col_right:
    st.subheader("Monthly Cash Flow Breakdown")
    fig_cf, ax_cf = plt.subplots(figsize=(5, 3.2))
    labels = ["Income", "Fixed + Var\nExpenses", "Remaining\nBefore Buy", "Remaining\nAfter Buy"]
    values = [income, total_expenses, cash_flow_before, cash_flow_after]
    bar_colors = ["#3498db", "#95a5a6", "#2ecc71", "#e74c3c" if cash_flow_after < 0 else "#1abc9c"]
    ax_cf.bar(labels, values, color=bar_colors)
    ax_cf.axhline(0, color="black", linewidth=0.8)
    ax_cf.set_ylabel("Amount (RM)")
    for i, v in enumerate(values):
        ax_cf.text(i, v + (income * 0.02 if v >= 0 else -income * 0.08), f"RM{v:.0f}", ha="center", fontsize=8.5, fontweight="bold")
    st.pyplot(fig_cf)

st.divider()

# ---------------------------------------------------------
# 6. Exact Decision Tree Visualization & Rules
# ---------------------------------------------------------
st.subheader("How the AI Decided (Decision Tree Rules)")
st.write(
    "Instead of a black-box guess, this **Decision Tree** splits purchases into clear if-then rules "
    "based on `price_ratio`, `days_wanted`, `is_need`, and `delay_days`."
)

fig_tree, ax_tree = plt.subplots(figsize=(12, 5.5))
plot_tree(
    clf,
    feature_names=feature_names,
    class_names=class_names,
    filled=True,
    rounded=True,
    fontsize=9,
    ax=ax_tree,
)
st.pyplot(fig_tree)

with st.expander("View Exact Text Rules & Summary Table"):
    st.code(export_text(clf, feature_names=feature_names), language="text")
    st.markdown(f"""
    **Your Input Summary**
    - **Monthly Goal:** RM {goal_total:.2f} (Normally **{months_to_goal_normal:.1f} months**, becomes **{months_to_goal_after:.1f} months** after buying *{item_name}*)
    - **Price Ratio:** `{price_ratio}` (`RM {item_price:.2f} / RM {disposable:.2f}`)
    - **Days Wanted:** `{days_wanted}` days
    - **Category (`is_need`):** `{is_need}` ({category})
    - **Delay Days:** `{delay_days}` days
    """)
