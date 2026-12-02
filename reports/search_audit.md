# Search audit

The recourse numbers in `recourse_summary*.md` are what the random search found. A random search can miss a suggestion that exists, so this audit runs the exhaustive grid search in `src/search.py` on the same applicants and compares the two. Made by `python -m src.search_audit`.

- Each comparison uses the applicants its published run sampled. Every count and share below is out of all of them, whether or not a search found anything.
- Random search results are read from `recourse_suggestions*.csv`, the files `src.recourse` saved.
- The grid tries 51 values per feature, so one step is 2.0% of the range a feature may move over. A region of approval narrower than one step can slip between two grid points. Grid coverage is therefore a floor for the models without rules. The last section shows how far it moves on coarser and finer grids.
- For the model with rules, coverage is exact at any resolution. Its best case is always a grid point and a failing best case proves that nothing else clears the bar.

| comparison                | model                        |   cutoff |   test applicants every model rejects |   sampled |
|:--------------------------|:-----------------------------|---------:|--------------------------------------:|----------:|
| Main comparison           | Logistic regression          |   0.2122 |                                 1,376 |       500 |
| Main comparison           | Gradient boosting (XGBoost)  |   0.1918 |                                 1,376 |       500 |
| Main comparison           | Neural network (MLP)         |   0.2628 |                                 1,376 |       500 |
| Rules, own cutoffs        | Gradient boosting (XGBoost)  |   0.1918 |                                 1,568 |       500 |
| Rules, own cutoffs        | XGBoost with monotonic rules |   0.2405 |                                 1,568 |       500 |
| Rules, same approval rate | Gradient boosting (XGBoost)  |   0.1918 |                                 1,897 |       500 |
| Rules, same approval rate | XGBoost with monotonic rules |   0.1886 |                                 1,897 |       500 |

## Coverage

Applicants with at least one suggestion that flips the decision.

| comparison                | model                        |   random search |   grid search |   found only by the grid |   found only by the random search |
|:--------------------------|:-----------------------------|----------------:|--------------:|-------------------------:|----------------------------------:|
| Main comparison           | Logistic regression          |     396 (79.2%) |   396 (79.2%) |                        0 |                                 0 |
| Main comparison           | Gradient boosting (XGBoost)  |     266 (53.2%) |   317 (63.4%) |                       51 |                                 0 |
| Main comparison           | Neural network (MLP)         |     271 (54.2%) |   293 (58.6%) |                       22 |                                 0 |
| Rules, own cutoffs        | Gradient boosting (XGBoost)  |     285 (57.0%) |   347 (69.4%) |                       62 |                                 0 |
| Rules, own cutoffs        | XGBoost with monotonic rules |     419 (83.8%) |   483 (96.6%) |                       64 |                                 0 |
| Rules, same approval rate | Gradient boosting (XGBoost)  |     309 (61.8%) |   353 (70.6%) |                       44 |                                 0 |
| Rules, same approval rate | XGBoost with monotonic rules |     365 (73.0%) |   447 (89.4%) |                       82 |                                 0 |

## Best case check

The best case moves every feature a suggestion may change as far as it may go. For the model with rules, a best case that still misses the bar proves no suggestion exists, so both right hand columns have to be 0 for it. For the other models the check proves nothing and the right hand columns count the applicants who show it.

| comparison                | model                        |   best case fails |   of those, the grid finds a suggestion |   of those, the random search finds one |
|:--------------------------|:-----------------------------|------------------:|----------------------------------------:|----------------------------------------:|
| Main comparison           | Logistic regression          |               120 |                                      16 |                                      16 |
| Main comparison           | Gradient boosting (XGBoost)  |               261 |                                      78 |                                      45 |
| Main comparison           | Neural network (MLP)         |               243 |                                      36 |                                      30 |
| Rules, own cutoffs        | Gradient boosting (XGBoost)  |               235 |                                      82 |                                      35 |
| Rules, own cutoffs        | XGBoost with monotonic rules |                17 |                                       0 |                                       0 |
| Rules, same approval rate | Gradient boosting (XGBoost)  |               212 |                                      65 |                                      34 |
| Rules, same approval rate | XGBoost with monotonic rules |                53 |                                       0 |                                       0 |

Under the model with rules every applicant is in exactly one of three groups.

| comparison                | model                        |   sampled |   proven to have no suggestion |   found by the random search |   missed by the random search | grid agrees with the proof   |
|:--------------------------|:-----------------------------|----------:|-------------------------------:|-----------------------------:|------------------------------:|:-----------------------------|
| Rules, own cutoffs        | XGBoost with monotonic rules |       500 |                             17 |                          419 |                            64 | yes                          |
| Rules, same approval rate | XGBoost with monotonic rules |       500 |                             53 |                          365 |                            82 | yes                          |

## Closest suggestion

For applicants both searches cover: which search found the closer suggestion. Distance is the one in `recourse_summary*.md`. The last three columns split the cases where the random search was closer by what its suggestion holds. An unrounded value is a last resort the random search keeps when rounding breaks the flip, such as 7.6% utilization. A value between two grid values is rounded but falls between two neighbouring values the grid tries. A suggestion made only of grid values cannot be closer, so the last column has to be 0.

| comparison                | model                        |   both found one |   grid closer |   same |   random search closer |   largest gap |   with an unrounded value |   with a value between two grid values |   with a grid point |
|:--------------------------|:-----------------------------|-----------------:|--------------:|-------:|-----------------------:|--------------:|--------------------------:|---------------------------------------:|--------------------:|
| Main comparison           | Logistic regression          |              396 |            31 |    365 |                      0 |               |                         0 |                                      0 |                   0 |
| Main comparison           | Gradient boosting (XGBoost)  |              266 |           227 |     35 |                      4 |          0.40 |                         3 |                                      1 |                   0 |
| Main comparison           | Neural network (MLP)         |              271 |           155 |    116 |                      0 |               |                         0 |                                      0 |                   0 |
| Rules, own cutoffs        | Gradient boosting (XGBoost)  |              285 |           227 |     54 |                      4 |          0.04 |                         2 |                                      2 |                   0 |
| Rules, own cutoffs        | XGBoost with monotonic rules |              419 |           308 |    111 |                      0 |               |                         0 |                                      0 |                   0 |
| Rules, same approval rate | Gradient boosting (XGBoost)  |              309 |           243 |     62 |                      4 |          0.07 |                         2 |                                      2 |                   0 |
| Rules, same approval rate | XGBoost with monotonic rules |              365 |           286 |     79 |                      0 |               |                         0 |                                      0 |                   0 |

## How demanding the missed suggestions are

A suggestion existing does not make it realistic. This table takes each covered applicant's lowest effort option on the grid and splits applicants by whether the random search had found anything for them. Effort is the score in `src/effort.py` with its hand set weights. The lowest effort is taken over every option the grid found, not over the three an app would show.

| comparison                | model                        | found by      |   applicants |   median lowest effort |   asked to cut debt payments 90%+ |
|:--------------------------|:-----------------------------|:--------------|-------------:|-----------------------:|----------------------------------:|
| Main comparison           | Logistic regression          | both searches |          396 |                   0.41 |                              0.0% |
| Main comparison           | Logistic regression          | only the grid |            0 |                        |                                   |
| Main comparison           | Gradient boosting (XGBoost)  | both searches |          266 |                   0.60 |                              9.8% |
| Main comparison           | Gradient boosting (XGBoost)  | only the grid |           51 |                   2.86 |                             90.2% |
| Main comparison           | Neural network (MLP)         | both searches |          271 |                   0.39 |                             13.7% |
| Main comparison           | Neural network (MLP)         | only the grid |           22 |                   2.24 |                             95.5% |
| Rules, own cutoffs        | Gradient boosting (XGBoost)  | both searches |          285 |                   0.55 |                              5.3% |
| Rules, own cutoffs        | Gradient boosting (XGBoost)  | only the grid |           62 |                   2.84 |                             87.1% |
| Rules, own cutoffs        | XGBoost with monotonic rules | both searches |          419 |                   0.51 |                             11.7% |
| Rules, own cutoffs        | XGBoost with monotonic rules | only the grid |           64 |                   2.70 |                            100.0% |
| Rules, same approval rate | Gradient boosting (XGBoost)  | both searches |          309 |                   0.48 |                              7.1% |
| Rules, same approval rate | Gradient boosting (XGBoost)  | only the grid |           44 |                   2.89 |                             93.2% |
| Rules, same approval rate | XGBoost with monotonic rules | both searches |          365 |                   0.51 |                             13.4% |
| Rules, same approval rate | XGBoost with monotonic rules | only the grid |           82 |                   2.72 |                             98.8% |

## Effort against distance

For applicants with two or more options on the grid: is any option both the closest and the easiest? `effort_vs_distance.md` asks the same question of the up to three suggestions the random search returned. Here both are taken over every option the grid found.

| comparison                | model                        |   applicants with 2+ options |   easiest is not the closest |   share |
|:--------------------------|:-----------------------------|-----------------------------:|-----------------------------:|--------:|
| Main comparison           | Logistic regression          |                          351 |                           27 |    7.7% |
| Main comparison           | Gradient boosting (XGBoost)  |                          290 |                          227 |   78.3% |
| Main comparison           | Neural network (MLP)         |                          259 |                          184 |   71.0% |
| Main comparison           | All models                   |                          900 |                          438 |   48.7% |
| Rules, own cutoffs        | Gradient boosting (XGBoost)  |                          314 |                          236 |   75.2% |
| Rules, own cutoffs        | XGBoost with monotonic rules |                          426 |                          301 |   70.7% |
| Rules, same approval rate | Gradient boosting (XGBoost)  |                          330 |                          242 |   73.3% |
| Rules, same approval rate | XGBoost with monotonic rules |                          403 |                          274 |   68.0% |

## Payment history

Average number of payments 90 or more days late, for applicants with and without a suggestion under each search.

| comparison                | model                        |   random search: no suggestion |   random search: a suggestion |   grid search: no suggestion |   grid search: a suggestion |
|:--------------------------|:-----------------------------|-------------------------------:|------------------------------:|-----------------------------:|----------------------------:|
| Main comparison           | Logistic regression          |                           2.70 |                          0.76 |                         2.70 |                        0.76 |
| Main comparison           | Gradient boosting (XGBoost)  |                           2.00 |                          0.42 |                         2.23 |                        0.54 |
| Main comparison           | Neural network (MLP)         |                           2.03 |                          0.43 |                         2.10 |                        0.50 |
| Rules, own cutoffs        | Gradient boosting (XGBoost)  |                           1.99 |                          0.33 |                         2.35 |                        0.46 |
| Rules, own cutoffs        | XGBoost with monotonic rules |                           2.75 |                          0.71 |                         2.24 |                        1.00 |
| Rules, same approval rate | Gradient boosting (XGBoost)  |                           2.02 |                          0.35 |                         2.27 |                        0.45 |
| Rules, same approval rate | XGBoost with monotonic rules |                           2.23 |                          0.53 |                         2.55 |                        0.80 |

## Rules experiment

Coverage of XGBoost with and without the monotonic rules, on applicants both versions reject. The interval comes from resampling those applicants 2,000 times. The random search's interval is in `rules_analysis.md`. Own cutoffs flatter the version with rules, because its cutoff is more lenient.

| comparison                | search   |   Gradient boosting (XGBoost) |   XGBoost with monotonic rules |   gain in points |   95% interval |
|:--------------------------|:---------|------------------------------:|-------------------------------:|-----------------:|---------------:|
| Rules, own cutoffs        | random   |                         57.0% |                          83.8% |             26.8 |                |
| Rules, own cutoffs        | grid     |                         69.4% |                          96.6% |             27.2 |   23.4 to 31.2 |
| Rules, same approval rate | random   |                         61.8% |                          73.0% |             11.2 |                |
| Rules, same approval rate | grid     |                         70.6% |                          89.4% |             18.8 |   15.4 to 22.6 |

Who the rules add under the grid search and how demanding their easiest option is. `rules_analysis.md` takes the easiest of the up to three suggestions the random search returned. Here it is the easiest of every option the grid found, so the two sets of effort numbers are not like for like.

| measure                                                      |   Rules, own cutoffs |   Rules, same approval rate |
|:-------------------------------------------------------------|---------------------:|----------------------------:|
| Covered by both                                              |                  347 |                         352 |
| Covered only with rules                                      |                  136 |                          95 |
| Covered only by plain                                        |                    0 |                           1 |
| Median lowest effort: covered by both, plain                 |                 0.72 |                        0.52 |
| Median lowest effort: covered by both, with rules            |                 0.42 |                        0.51 |
| Median lowest effort: covered only with rules                |                 2.51 |                        2.71 |
| Asked to cut debt payments 90%+: covered by both, with rules |                 5.5% |                       14.8% |
| Asked to cut debt payments 90%+: covered only with rules     |                69.1% |                       82.1% |

## Resolution

Grid coverage for the models without rules at different numbers of values per feature. A finer grid does not always contain every point of a coarser one, so a count can dip as well as rise. The model with rules is left out because its coverage does not depend on the grid.

| comparison                | model                       |   11 values |   26 values |   51 values |   101 values |
|:--------------------------|:----------------------------|------------:|------------:|------------:|-------------:|
| Main comparison           | Logistic regression         | 396 (79.2%) | 396 (79.2%) | 396 (79.2%) |  396 (79.2%) |
| Main comparison           | Gradient boosting (XGBoost) | 305 (61.0%) | 316 (63.2%) | 317 (63.4%) |  320 (64.0%) |
| Main comparison           | Neural network (MLP)        | 292 (58.4%) | 292 (58.4%) | 293 (58.6%) |  293 (58.6%) |
| Rules, own cutoffs        | Gradient boosting (XGBoost) | 336 (67.2%) | 345 (69.0%) | 347 (69.4%) |  348 (69.6%) |
| Rules, same approval rate | Gradient boosting (XGBoost) | 344 (68.8%) | 353 (70.6%) | 353 (70.6%) |  354 (70.8%) |
