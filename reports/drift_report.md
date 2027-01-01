# Monitoring and Drift Report

System: Student Success Prediction System

Method: Population Stability Index (PSI) for each model input.
PSI below 0.10 is stable, 0.10 to 0.25 is watch, and above 0.25 is a drift alert.

## Held-out test data

Reference rows: 316
Current rows: 79
Missing values in current inputs: 0
Maximum PSI: 0.088
Overall status: stable
Alert features: none
Watch features: none

| Feature | Reference | Current | PSI | Status |
| --- | ---: | ---: | ---: | --- |
| G1 | 10.9399 | 10.7848 | 0.0062 | stable |
| studytime | 2.038 | 2.0253 | 0.0112 | stable |
| failures | 0.3323 | 0.3418 | 0.0261 | stable |
| absences | 5.538 | 6.3924 | 0.0446 | stable |
| internet | 0.8323 | 0.8354 | 0.0001 | stable |
| famsup | 0.6234 | 0.5696 | 0.012 | stable |
| schoolsup | 0.1329 | 0.1139 | 0.0033 | stable |
| paid | 0.4873 | 0.3418 | 0.088 | stable |
| higher | 0.9399 | 0.9873 | 0.0763 | stable |
| health | 3.5665 | 3.5063 | 0.0061 | stable |

Reference predictions: {"average_success_probability": 0.6016, "need_support_rate": 0.3829, "high_risk_rate": 0.3354}
Current predictions: {"average_success_probability": 0.5569, "need_support_rate": 0.4557, "high_risk_rate": 0.4304}

## Simulated drift scenario (not real students)

Reference rows: 316
Current rows: 79
Missing values in current inputs: 0
Maximum PSI: 4.5734
Overall status: drift_alert
Alert features: studytime, absences, internet
Watch features: none

| Feature | Reference | Current | PSI | Status |
| --- | ---: | ---: | ---: | --- |
| G1 | 10.9399 | 10.7848 | 0.0062 | stable |
| studytime | 2.038 | 1.6835 | 0.3281 | drift_alert |
| failures | 0.3323 | 0.3418 | 0.0261 | stable |
| absences | 5.538 | 17.7848 | 4.5734 | drift_alert |
| internet | 0.8323 | 0.5443 | 0.4101 | drift_alert |
| famsup | 0.6234 | 0.5696 | 0.012 | stable |
| schoolsup | 0.1329 | 0.1139 | 0.0033 | stable |
| paid | 0.4873 | 0.3418 | 0.088 | stable |
| higher | 0.9399 | 0.9873 | 0.0763 | stable |
| health | 3.5665 | 3.5063 | 0.0061 | stable |

Reference predictions: {"average_success_probability": 0.6016, "need_support_rate": 0.3829, "high_risk_rate": 0.3354}
Current predictions: {"average_success_probability": 0.5497, "need_support_rate": 0.443, "high_risk_rate": 0.4177}

## Monitoring actions

- Check /health and /metrics regularly.
- Review input distributions and prediction rates for each new student cohort.
- Investigate any feature with PSI above 0.25 before trusting predictions.
- Collect approved local outcome data and retrain only after validation and fairness review.
- Keep a human decision-maker in the loop; predictions offer support, never punishment.
