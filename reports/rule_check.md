| model                        | feature               |   applicants_with_any_wrong_way_move |   applicants_with_a_material_one |   largest_wrong_way_move |
|:-----------------------------|:----------------------|-------------------------------------:|---------------------------------:|-------------------------:|
| Logistic regression          | revolving_utilization |                                    0 |                                0 |                   0      |
| Logistic regression          | monthly_debt          |                                  300 |                               24 |                   0.2299 |
| Logistic regression          | monthly_income        |                                  289 |                               75 |                   0.0884 |
| Gradient boosting (XGBoost)  | revolving_utilization |                                  300 |                              298 |                   0.1642 |
| Gradient boosting (XGBoost)  | monthly_debt          |                                  300 |                              109 |                   0.1132 |
| Gradient boosting (XGBoost)  | monthly_income        |                                  300 |                              162 |                   0.2679 |
| Neural network (MLP)         | revolving_utilization |                                  258 |                                5 |                   0.0138 |
| Neural network (MLP)         | monthly_debt          |                                  268 |                               47 |                   0.0895 |
| Neural network (MLP)         | monthly_income        |                                  272 |                              173 |                   0.2924 |
| XGBoost with monotonic rules | revolving_utilization |                                    0 |                                0 |                   0      |
| XGBoost with monotonic rules | monthly_debt          |                                    0 |                                0 |                   0      |
| XGBoost with monotonic rules | monthly_income        |                                    0 |                                0 |                   0      |
