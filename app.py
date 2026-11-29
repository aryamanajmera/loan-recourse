"""Streamlit app: enter an applicant, see the decision and what would change it.

Run from the project root:  streamlit run app.py
"""
import pandas as pd
import streamlit as st

from src.config import ACTIONABLE, FEATURES, INTEGER_FEATURES, MODEL_NAMES
from src.recourse import load_meta, load_model, make_explainer, p_default, suggest

st.set_page_config(page_title="Loan decisions with recourse", page_icon="🧭", layout="centered")

LABELS = {
    "revolving_utilization": "Credit card utilization",
    "monthly_income": "Monthly income",
    "monthly_debt": "Monthly debt payments",
    "open_credit_lines": "Open credit lines and loans",
    "real_estate_loans": "Real estate loans",
    "age": "Age",
    "dependents": "Dependents",
    "late_30_59": "Times 30 to 59 days late",
    "late_60_89": "Times 60 to 89 days late",
    "late_90": "Times 90+ days late",
}

# Made up applicants for the demo. None of these are rows from the dataset.
PRESETS = {
    "Maxed out cards": dict(revolving_utilization=95, monthly_income=4200, monthly_debt=1900, open_credit_lines=4,
                            real_estate_loans=0, age=33, dependents=1, late_30_59=2, late_60_89=0, late_90=0),
    "Solid record": dict(revolving_utilization=8, monthly_income=9500, monthly_debt=1800, open_credit_lines=9,
                         real_estate_loans=1, age=48, dependents=1, late_30_59=0, late_60_89=0, late_90=0),
    "History of late payments": dict(revolving_utilization=60, monthly_income=5200, monthly_debt=1500, open_credit_lines=7,
                                     real_estate_loans=1, age=41, dependents=2, late_30_59=3, late_60_89=1, late_90=2),
    "Borderline (the models disagree)": dict(revolving_utilization=95, monthly_income=4200, monthly_debt=1900, open_credit_lines=6,
                                             real_estate_loans=0, age=29, dependents=0, late_30_59=1, late_60_89=0, late_90=0),
}


@st.cache_resource
def load_everything():
    meta = load_meta()
    models = {name: load_model(name) for name in MODEL_NAMES}
    explainers = {name: make_explainer(model, meta) for name, model in models.items()}
    return meta, models, explainers


def apply_preset():
    for feature, value in PRESETS[st.session_state["preset"]].items():
        st.session_state[feature] = value


def show(feature: str, value: float) -> str:
    if feature == "revolving_utilization":
        return f"{value:.0%}"
    if feature in ("monthly_income", "monthly_debt"):
        return f"${value:,.0f}"
    return f"{value:.0f}"


meta, models, explainers = load_everything()

# ----------------------------------------------------------------------------
# Sidebar: the applicant
# ----------------------------------------------------------------------------
with st.sidebar:
    st.header("Applicant")
    st.selectbox("Start from an example", list(PRESETS), key="preset", on_change=apply_preset)
    if "age" not in st.session_state:
        apply_preset()

    st.subheader("Money")
    st.number_input(LABELS["monthly_income"] + " ($)", 0, 100_000, step=100, key="monthly_income")
    st.number_input(LABELS["monthly_debt"] + " ($)", 0, 100_000, step=50, key="monthly_debt")
    st.slider(LABELS["revolving_utilization"] + " (%)", 0, 200, key="revolving_utilization",
              help="Balance divided by credit limit. Above 100 means over the limit.")

    st.subheader("Credit history")
    st.number_input(LABELS["open_credit_lines"], 0, 60, key="open_credit_lines")
    st.number_input(LABELS["real_estate_loans"], 0, 20, key="real_estate_loans")
    for feature in ("late_30_59", "late_60_89", "late_90"):
        st.number_input(LABELS[feature] + " (last 2 years)", 0, 20, key=feature)

    st.subheader("Personal")
    st.number_input(LABELS["age"], 18, 100, key="age")
    st.number_input(LABELS["dependents"], 0, 20, key="dependents")

values = {feature: st.session_state[feature] for feature in FEATURES}
values["revolving_utilization"] /= 100
applicant = pd.DataFrame([values])[FEATURES].astype(
    {f: "int64" if f in INTEGER_FEATURES else "float64" for f in FEATURES}
)

# ----------------------------------------------------------------------------
# Main: decision and recourse
# ----------------------------------------------------------------------------
st.title("Loan decisions with recourse")
st.caption(
    "A model approves or declines a loan application. When it declines, the app looks for the "
    "smallest realistic changes that would flip the decision."
)

model_label = st.radio("Model", list(MODEL_NAMES.values()), index=1, horizontal=True)
model_name = {label: name for name, label in MODEL_NAMES.items()}[model_label]
model, threshold = models[model_name], meta["thresholds"][model_name]
risk = float(p_default(model, applicant)[0])
approved = risk < threshold

left, middle, right = st.columns(3)
left.metric("Decision", "Approved" if approved else "Declined")
middle.metric("Estimated default risk", f"{risk:.1%}")
right.metric("Approved when below", f"{threshold:.1%}")

if approved:
    st.success("This applicant is approved. Try the other examples in the sidebar to see a declined one.")
else:
    st.subheader("What would change this decision")
    suggestions = suggest(model, threshold, meta, explainers[model_name], applicant)
    if suggestions.empty:
        st.warning(
            "No realistic change to income, debt payments or card utilization flips this decision. "
            "It is driven by things a suggestion can't touch, such as payment history, which only time changes."
        )
    elif suggestions["effort"].notna().all() and len(suggestions) > 1:
        # the closest option is not always the easiest one, so let the reader rank by either
        ranking = st.radio("Rank options by", ["Distance", "Effort"], horizontal=True)
        suggestions = suggestions.sort_values(ranking.lower())
    current = applicant.iloc[0]
    for number, (_, option) in enumerate(suggestions.iterrows(), start=1):
        with st.container(border=True):
            st.markdown(f"**Option {number}**")
            for feature in ACTIONABLE:
                if abs(option[feature] - current[feature]) > 1e-9:
                    st.markdown(f"- {LABELS[feature]}: {show(feature, current[feature])} → **{show(feature, option[feature])}**")
            notes = [f"risk after {option['p_default']:.1%}", f"distance {option['distance']:.2f}"]
            if pd.notna(option["effort"]):
                notes.append(f"effort {option['effort']:.2f}")
            st.caption(" · ".join(notes))

with st.expander("How this works"):
    st.markdown(
        f"""
- Four models are trained on the public *Give Me Some Credit* dataset to estimate the chance a
  borrower falls 90+ days behind within two years. You are looking at **{MODEL_NAMES[model_name]}**.
- The last one is XGBoost with common sense rules built in, such as "more income never raises the
  risk". It is as accurate as plain XGBoost and leaves more people a way to flip the decision.
- An applicant is declined when that estimated risk is at or above the model's cutoff.
- Suggestions come from [DiCE](https://github.com/interpretml/DiCE), which searches for nearby
  applicants the model would approve. Each one is then pulled back to the smallest change that still
  flips the decision and checked against the model again.
- Suggestions may lower card utilization, lower monthly debt payments or raise income by up to 50%.
  Age, dependents and past late payments are locked.
- **Distance** adds up how far each changed feature moves, measured in typical spreads (median
  absolute deviations) of that feature. Lower means a smaller change.
- **Effort** asks how hard the change is for this person. Each change is measured as a share of
  where they start, then weighted by how hard that kind of change is: card utilization 1, debt
  payments 2, income 3. Lower means easier. The weights are a judgment call, not fitted to data.
"""
    )

st.caption("A student project on public data. Not a real lending decision and not financial advice.")
