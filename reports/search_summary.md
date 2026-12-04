# What the grid search shows

The grid search finds every option for a rejected applicant, often a dozen or more. An applicant is shown at most 3 of them, picked by `shortlist()` in `src/search.py`: the closest option, the easiest option by the effort score in `src/effort.py` and then the closest of the rest that is different advice from those. This report describes what that puts in front of the applicants of the three published comparisons, the same applicants as in `search_audit.md`. Shares are out of everyone sampled unless a table says otherwise.

Made by `python -m src.search_summary` with 51 values per feature.

Read every number here with these limits in mind:
- Which option is the easiest depends on the effort weights, which are a judgment call.
- For the models without rules the options are the ones a grid of 51 values per feature finds. A finer grid can find more.
- Two options count as the same advice when they change the same features or when one is the other with extra steps: it changes more features without asking for at least 20% less on any feature the other changes. The 20% is a judgment call as well.
- The closest and the easiest are both shown even when they are the same advice. The last table counts how often one is the other with extra steps.

## What is shown

The columns are those of `recourse_summary*.md`, which describe the up to three suggestions the random search returned. The two are not like for like. The random search kept the three closest suggestions that differ and found a suggestion for fewer applicants. The bar is the one the search is held to: risk below the cutoff minus the safety margin.

| comparison                | model                        |   applicants with a suggestion |   suggestions per applicant |   suggestions that clear the bar |   mean features changed |   median distance |   applicants with a one feature fix |
|:--------------------------|:-----------------------------|-------------------------------:|----------------------------:|---------------------------------:|------------------------:|------------------:|------------------------------------:|
| Main comparison           | Logistic regression          |                    396 (79.2%) |                        0.88 |                           100.0% |                    1.11 |              2.58 |                         392 (78.4%) |
| Main comparison           | Gradient boosting (XGBoost)  |                    317 (63.4%) |                        1.48 |                           100.0% |                    2.03 |              3.24 |                         172 (34.4%) |
| Main comparison           | Neural network (MLP)         |                    293 (58.6%) |                        1.34 |                           100.0% |                    1.51 |              1.77 |                         244 (48.8%) |
| Rules, own cutoffs        | Gradient boosting (XGBoost)  |                    347 (69.4%) |                        1.64 |                           100.0% |                    2.04 |              3.10 |                         185 (37.0%) |
| Rules, own cutoffs        | XGBoost with monotonic rules |                    483 (96.6%) |                        2.26 |                           100.0% |                    1.80 |              2.17 |                         303 (60.6%) |
| Rules, same approval rate | Gradient boosting (XGBoost)  |                    353 (70.6%) |                        1.75 |                           100.0% |                    1.92 |              2.15 |                         230 (46.0%) |
| Rules, same approval rate | XGBoost with monotonic rules |                    447 (89.4%) |                        2.09 |                           100.0% |                    1.88 |              2.40 |                         258 (51.6%) |

## How many suggestions an applicant sees

| comparison                | model                        |   sampled |   none |   one |   two |   three |
|:--------------------------|:-----------------------------|----------:|-------:|------:|------:|--------:|
| Main comparison           | Logistic regression          |       500 |    104 |   353 |    43 |       0 |
| Main comparison           | Gradient boosting (XGBoost)  |       500 |    183 |    54 |   105 |     158 |
| Main comparison           | Neural network (MLP)         |       500 |    207 |    61 |    85 |     147 |
| Rules, own cutoffs        | Gradient boosting (XGBoost)  |       500 |    153 |    61 |    97 |     189 |
| Rules, own cutoffs        | XGBoost with monotonic rules |       500 |     17 |    89 |   143 |     251 |
| Rules, same approval rate | Gradient boosting (XGBoost)  |       500 |    147 |    52 |    79 |     222 |
| Rules, same approval rate | XGBoost with monotonic rules |       500 |     53 |    97 |   100 |     250 |

## The closest and the easiest

For applicants with two or more options on the grid. "Two different options" is the same count as "easiest is not the closest" in `search_audit.md`. The last column is the reason the shortlist does not simply take the three closest options that differ, which is how the random search picks. That rule is `pick_distinct()` in `src/search.py` and it would leave the easiest option off the list this often.

| comparison                | model                        |   applicants with 2+ options |   one option is both |   two different options |   of those, one is the other with extra steps |   easiest missing from the three closest that differ |
|:--------------------------|:-----------------------------|-----------------------------:|---------------------:|------------------------:|----------------------------------------------:|-----------------------------------------------------:|
| Main comparison           | Logistic regression          |                          351 |                  324 |                      27 |                                            27 |                                             0 (0.0%) |
| Main comparison           | Gradient boosting (XGBoost)  |                          290 |                   63 |                     227 |                                            30 |                                          118 (40.7%) |
| Main comparison           | Neural network (MLP)         |                          259 |                   75 |                     184 |                                            24 |                                           62 (23.9%) |
| Rules, own cutoffs        | Gradient boosting (XGBoost)  |                          314 |                   78 |                     236 |                                            28 |                                          117 (37.3%) |
| Rules, own cutoffs        | XGBoost with monotonic rules |                          426 |                  125 |                     301 |                                            20 |                                          123 (28.9%) |
| Rules, same approval rate | Gradient boosting (XGBoost)  |                          330 |                   88 |                     242 |                                            33 |                                          110 (33.3%) |
| Rules, same approval rate | XGBoost with monotonic rules |                          403 |                  129 |                     274 |                                            31 |                                          129 (32.0%) |
