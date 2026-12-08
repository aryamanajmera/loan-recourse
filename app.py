"""Streamlit app: enter an applicant, see the decision and what would change it.

Run from the project root:  streamlit run app.py
"""
import streamlit as st

from src.config import ACTIONABLE, FEATURES, MODEL_NAMES
from src.examples import EXAMPLES as PRESETS, to_frame
from src.search import STEPS, card_names, lowest_risk, obeys_rules, suggest
from src.shared import load_meta, load_model, p_default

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

@st.cache_resource
def load_everything():
    meta = load_meta()
    models = {name: load_model(name) for name in MODEL_NAMES}
    return meta, models


def apply_preset():
    for feature, value in PRESETS[st.session_state["preset"]].items():
        st.session_state[feature] = value


def why_no_suggestion(proven: bool, lowest: float, threshold: float) -> str:
    """What to tell a declined applicant who gets no suggestion.

    `lowest` is the lowest risk the allowed changes reach. `proven` says whether nothing can
    go lower, which holds for the model with rules, or whether it is only the lowest the search
    tried. A suggestion needs the risk half a percentage point under the cutoff, so a lowest
    risk under the cutoff and inside that margin gets a different answer from one over it."""
    if proven:
        opening = "No allowed change lowers the risk enough to meet the app's safety margin for a suggestion."
        reached = "With card utilization, debt payments and income moved as far as allowed the risk would be"
        how_sure = "Under this model that is proven: no smaller change can do better."
        no_lower = "Under this model no other allowed change brings the risk lower than that."
    else:
        opening = ("The search found no allowed change that lowers the risk enough to meet the app's safety "
                   "margin for a suggestion.")
        reached = "The lowest risk among the combinations it tried is"
        how_sure = (f"It tries up to {STEPS} values each of card utilization, debt payments and income, so it can miss "
                    "a change that only works in a very narrow range.")
        no_lower = how_sure
    if lowest < threshold:
        return (f"{opening} The app only suggests a change that brings the risk more than half a percentage "
                f"point below the cutoff. {reached} {lowest:.2%}. That is below the cutoff of {threshold:.2%}, so "
                f"this applicant could still be approved, but with less room to spare than the app asks for. {no_lower}")
    held_by = "something" if proven else "most likely something"
    return (f"{opening} {reached} {lowest:.1%}, which is not below the cutoff of {threshold:.1%}. {how_sure} "
            f"What holds the decision is {held_by} a suggestion can't touch, such as payment history, which "
            "only time changes.")


def show(feature: str, value: float) -> str:
    if feature == "revolving_utilization":
        return f"{value:.0%}"
    if feature in ("monthly_income", "monthly_debt"):
        return f"${value:,.0f}"
    return f"{value:.0f}"


meta, models = load_everything()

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

applicant = to_frame({feature: st.session_state[feature] for feature in FEATURES})

# ----------------------------------------------------------------------------
# Main: decision and recourse
# ----------------------------------------------------------------------------
st.title("Loan decisions with recourse")
st.caption(
    "A model approves or declines a loan application. When it declines, the app searches for small, "
    "allowed changes that would flip the decision."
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
    suggestions = suggest(model, threshold, meta, None, applicant)
    suggestions["name"] = card_names(suggestions["distance"], suggestions["effort"])
    if suggestions.empty:
        st.warning(why_no_suggestion(obeys_rules(model), lowest_risk(model, applicant), threshold))
    elif len(suggestions) > 1:
        # the closest option is not always the easiest one, so let the reader rank by either
        ranking = st.radio("Rank options by", ["Distance", "Effort"], horizontal=True)
        suggestions = suggestions.sort_values(ranking.lower(), kind="stable")
    current = applicant.iloc[0]
    for _, option in suggestions.iterrows():
        with st.container(border=True):
            st.markdown(f"**{option['name']}**")
            for feature in ACTIONABLE:
                if abs(option[feature] - current[feature]) > 1e-9:
                    st.markdown(f"- {LABELS[feature]}: {show(feature, current[feature])} → **{show(feature, option[feature])}**")
            st.caption(f"risk after {option['p_default']:.1%} · distance {option['distance']:.2f} · effort {option['effort']:.2f}")

with st.expander("How this works"):
    st.markdown(
        f"""
- Four models are trained on the public *Give Me Some Credit* dataset to estimate the chance a
  borrower falls 90+ days behind within two years. You are looking at **{MODEL_NAMES[model_name]}**.
- The last one is XGBoost with common sense rules built in, such as "more income never raises the
  risk". Its ROC AUC on the test set is nearly identical to plain XGBoost's. More applicants get a
  suggestion under it, though for most of those extra applicants even the easiest one means cutting
  debt payments by 90% or more.
- An applicant is declined when that estimated risk is at or above the model's cutoff.
- Suggestions come from an exhaustive search. It tries every combination of up to {STEPS} values for each
  of the three things a suggestion may change and keeps the smallest changes that bring the risk
  below the cutoff with half a percentage point to spare. Every suggestion was checked against the
  model exactly as it is shown.
- You see up to three of them: the **closest**, the **easiest** (the one with the lowest effort
  score) and the closest of the rest that offers a different trade-off. When one suggestion is both
  the closest and the easiest it says so.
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
