| model                        | stage    |   coverage |   validity |   options_per_applicant |   mean_features_changed |   median_distance |   one_feature_fix |
|:-----------------------------|:---------|-----------:|-----------:|------------------------:|------------------------:|------------------:|------------------:|
| Gradient boosting (XGBoost)  | dice_raw |      0.57  |          1 |                   1.646 |                   1.774 |             5.541 |             0.33  |
| Gradient boosting (XGBoost)  | refined  |      0.57  |          1 |                   1.01  |                   1.572 |             3.463 |             0.448 |
| XGBoost with monotonic rules | dice_raw |      0.838 |          1 |                   2.434 |                   1.77  |             5.301 |             0.488 |
| XGBoost with monotonic rules | refined  |      0.838 |          1 |                   1.588 |                   1.474 |             2.494 |             0.66  |
