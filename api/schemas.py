"""What the API accepts, what it returns and what it says when a request breaks a rule.

The ranges are the app's form. Nothing a caller sends is rounded, capped, filled in or
converted: a value that breaks its rule is refused by name.
"""
from typing import Annotated, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, Strict

from src.config import MODEL_NAMES

INCOME_LIMIT = 100_000  # the most monthly income or debt payments can be, here and in the search

# field: (lowest, highest, whole numbers only, what to tell a caller who breaks the rule)
RULES = {
    "revolving_utilization": (0, 200, True, "revolving_utilization must be a whole percentage from 0 to 200."),
    "monthly_income": (0, INCOME_LIMIT, False, "monthly_income must be an amount from 0 to 100000 dollars."),
    "monthly_debt": (0, INCOME_LIMIT, False, "monthly_debt must be an amount from 0 to 100000 dollars."),
    "open_credit_lines": (0, 60, True, "open_credit_lines must be a whole number from 0 to 60."),
    "real_estate_loans": (0, 20, True, "real_estate_loans must be a whole number from 0 to 20."),
    "age": (18, 100, True, "age must be a whole number of years from 18 to 100."),
    "dependents": (0, 20, True, "dependents must be a whole number from 0 to 20."),
    "late_30_59": (0, 20, True, "late_30_59 must be a whole number from 0 to 20."),
    "late_60_89": (0, 20, True, "late_60_89 must be a whole number from 0 to 20."),
    "late_90": (0, 20, True, "late_90 must be a whole number from 0 to 20."),
}
NAMES = list(MODEL_NAMES)
MODEL_RULE = f"model must be one of {', '.join(NAMES[:-1])} or {NAMES[-1]}."

NOT_JSON = "The body must be valid JSON."
NOT_AN_OBJECT = "The body must be a JSON object with the fields model and the ten applicant fields."
NOT_SENT_AS_JSON = "Send the body as JSON with the header Content-Type: application/json."
SERVER_FAULT = "The server could not complete the request."


def required(field: str) -> str:
    return f"{field} is required."


def unknown(field: str) -> str:
    return f"{field} is not a field this API accepts."


def too_many(seconds: int) -> str:
    return f"Too many requests. Try again in {seconds} second{'' if seconds == 1 else 's'}."


def whole(value: float) -> float:
    """Refuse 95.5 where a whole number is required. 95.0 is a whole number and passes."""
    if not value.is_integer():
        raise ValueError("not a whole number")
    return value


def number(low: float, high: float, whole_only: bool, message: str):
    """A field's type, from its row of RULES: a JSON number inside the range, never a string
    or true or false."""
    checks = [AfterValidator(whole)] if whole_only else []
    extra = {"multipleOf": 1} if whole_only else None
    return Annotated[float, Strict(), Field(ge=low, le=high, json_schema_extra=extra), *checks]


Percent = number(*RULES["revolving_utilization"])
Dollars = number(*RULES["monthly_income"])
Lines = number(*RULES["open_credit_lines"])
Years = number(*RULES["age"])
Count = number(*RULES["real_estate_loans"])


EXAMPLE = dict(model="gradient_boosting", revolving_utilization=95, monthly_income=4200, monthly_debt=1900,
               open_credit_lines=4, real_estate_loans=0, age=33, dependents=1, late_30_59=2, late_60_89=0, late_90=0)

# The API's own answers for EXAMPLE, shown on the docs page. A test checks they are still what it returns.
SCORE_EXAMPLE = {'model': 'gradient_boosting',
 'decision': 'declined',
 'estimated_default_risk': 0.25482866168022156,
 'approval_cutoff': 0.1917981505393982}
RECOURSE_EXAMPLE = {'model': 'gradient_boosting',
 'decision': 'declined',
 'estimated_default_risk': 0.25482866168022156,
 'approval_cutoff': 0.1917981505393982,
 'suggestions': [{'label': 'Closest',
                  'changes': {'monthly_debt': {'from': 1900.0, 'to': 0.0}},
                  'estimated_default_risk_after': 0.15788695216178894,
                  'distance': 1.7288685323540165,
                  'effort': 2.0},
                 {'label': 'Another way',
                  'changes': {'revolving_utilization': {'from': 95, 'to': 72},
                              'monthly_debt': {'from': 1900.0, 'to': 1710.0},
                              'monthly_income': {'from': 4200.0, 'to': 4830.0}},
                  'estimated_default_risk_after': 0.18673835694789886,
                  'distance': 2.1165003039005574,
                  'effort': 0.8921052631578947},
                 {'label': 'Easiest',
                  'changes': {'revolving_utilization': {'from': 95, 'to': 58}},
                  'estimated_default_risk_after': 0.15793657302856445,
                  'distance': 2.5212594126876113,
                  'effort': 0.3894736842105263}],
 'change_below_cutoff_found': None,
 'no_suggestion_proven': None,
 'lowest_estimated_default_risk': None}
MODELS_EXAMPLE = {'models': [{'name': 'logistic_regression',
             'label': 'Logistic regression',
             'approval_cutoff': 0.21217546921804137,
             'can_prove_no_suggestion': False},
            {'name': 'gradient_boosting',
             'label': 'Gradient boosting (XGBoost)',
             'approval_cutoff': 0.1917981505393982,
             'can_prove_no_suggestion': False},
            {'name': 'neural_network',
             'label': 'Neural network (MLP)',
             'approval_cutoff': 0.2628432255179379,
             'can_prove_no_suggestion': False},
            {'name': 'gradient_boosting_monotone',
             'label': 'XGBoost with monotonic rules',
             'approval_cutoff': 0.24050992727279663,
             'can_prove_no_suggestion': True}]}


class Applicant(BaseModel):
    """One applicant and the model to judge them with. All eleven fields are required."""
    model_config = ConfigDict(extra="forbid", json_schema_extra={"examples": [EXAMPLE]})

    # Literal takes the four names from config, so the API accepts exactly the models the app shows
    model: Literal[tuple(NAMES)] = Field(description="Which model decides. There is no default.")
    revolving_utilization: Percent = Field(description="Card balances as a whole percentage of credit limits. 95 means 95%.")
    monthly_income: Dollars = Field(description="Monthly income in dollars. Cents are allowed.")
    monthly_debt: Dollars = Field(description="Monthly debt payments in dollars. Cents are allowed.")
    open_credit_lines: Lines = Field(description="Open credit lines and loans.")
    real_estate_loans: Count = Field(description="Real estate loans and lines.")
    age: Years = Field(description="Age in years.")
    dependents: Count = Field(description="Number of dependents.")
    late_30_59: Count = Field(description="Times 30 to 59 days late in the last two years.")
    late_60_89: Count = Field(description="Times 60 to 89 days late in the last two years.")
    late_90: Count = Field(description="Times 90 or more days late in the last two years.")


# What comes back. The endpoints build plain dicts and these describe them on the docs page.
# A test checks every answer the tests get against them.

class Score(BaseModel):
    model_config = ConfigDict(extra="forbid", json_schema_extra={"examples": [SCORE_EXAMPLE]})
    model: str
    decision: Literal["approved", "declined"]
    estimated_default_risk: float = Field(description="The model's estimate that the applicant falls 90 or more days "
                                                      "behind within two years, unrounded, from 0 to 1.")
    approval_cutoff: float = Field(description="Approved when the risk is below this, unrounded, from 0 to 1.")


class Change(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)
    from_: float = Field(alias="from")
    to: float


class Changes(BaseModel):
    """Only the fields a suggestion changes, in the units the caller sent."""
    model_config = ConfigDict(extra="forbid")
    revolving_utilization: Change | None = None
    monthly_debt: Change | None = None
    monthly_income: Change | None = None


class Suggestion(BaseModel):
    model_config = ConfigDict(extra="forbid")
    label: Literal["Closest", "Easiest", "Closest and easiest", "Another way"]
    changes: Changes
    estimated_default_risk_after: float = Field(description="The risk with the changes made, scored the way /score "
                                                            "scores a request.")
    distance: float = Field(description="How far the changed fields move, in typical spreads of each field. "
                                        "Lower means a smaller change.")
    effort: float = Field(description="Each change as a share of where the applicant starts, weighted 1 for card "
                                      "utilization, 2 for debt payments and 3 for income. Lower means easier.")


class Recourse(Score):
    model_config = ConfigDict(extra="forbid", json_schema_extra={"examples": [RECOURSE_EXAMPLE]})
    suggestions: list[Suggestion] = Field(description="Up to three, closest first. Empty for an approved applicant.")
    change_below_cutoff_found: bool | None = Field(
        description="With no suggestion: whether the search found an allowed change that brings the risk below the "
                    "approval cutoff, though not by the safety margin. Under gradient_boosting_monotone false is "
                    "proven: no allowed change can. Under the other three models false means the search found none "
                    "and a change between the values it checked could still work. Null when it does not apply.")
    no_suggestion_proven: bool | None = Field(
        description="With no suggestion: whether the model proves that no allowed change clears the safety margin. "
                    "Only gradient_boosting_monotone can. Null when it does not apply.")
    lowest_estimated_default_risk: float | None = Field(
        description="With no suggestion: the lowest risk reached, proven for gradient_boosting_monotone and the "
                    "lowest the search found for the others. Null when it does not apply.")


class ModelInfo(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str
    label: str
    approval_cutoff: float
    can_prove_no_suggestion: bool


class Models(BaseModel):
    model_config = ConfigDict(extra="forbid", json_schema_extra={"examples": [MODELS_EXAMPLE]})
    models: list[ModelInfo]


class Health(BaseModel):
    model_config = ConfigDict(extra="forbid")
    status: Literal["ok"]


class Error(BaseModel):
    model_config = ConfigDict(extra="forbid")
    field: str | None = Field(description="The field to fix, or null when the problem is the whole request.")
    message: str


class Errors(BaseModel):
    model_config = ConfigDict(extra="forbid")
    errors: list[Error]
