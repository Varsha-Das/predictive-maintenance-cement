# Predictive Maintenance for Kilns & Mills (JK Cement case)

At over 90% clinker utilisation, an unplanned kiln stop is lost output. For each asset and day, the model gives the **probability of breakdown in the next 7 days**, the likely failure mode, the top sensor drivers and a draft work order. Its alert threshold is set in rupees, within an inspection budget.

**Context:** Havish M Consulting internship assessment, Part B (use case 2.3) · Varsha Das · October 2026

> **Disclaimer:** This was built as an independent internship assessment for Havish M Consulting. It uses public, proxy or synthetic data only and is not affiliated with, endorsed by, or based on confidential data from the company named. Figures marked illustrative are assumptions.

## Approach
- **Data:** synthetic, physics-informed sensor data for 31 assets (vibration, bearing and oil temperature, motor current, load, ambient temperature) with a hidden P-F degradation curve, 5 failure modes and realistic confounders: summer heat, monsoon load dips and new lines with short histories
- **Features:** written the way a vibration analyst reads a machine: deviation from each asset's post-maintenance baseline, temperature rise over ambient, load-normalised vibration and current, rolling trends, kurtosis, days since maintenance
- **Models:** fixed and per-asset-tuned alarms, logistic regression, **LightGBM**, a failure-mode classifier, and an isolation forest for failure types never seen in training
- **Validation:** time split with 7-day purges at each boundary, the test period used once, and leakage checks with truncated data and shuffled labels

## Key results (test period)
- **30 of 33 breakdowns caught**, against 21 for tuned alarms, within the same false-alarm budget (PR-AUC 0.684 vs 0.541 for logistic regression)
- **Failure-mode diagnosis** is 88% accurate; the first alert names the right mode for 29 of 30 events
- **Unseen failures:** the isolation forest flags 7 of 9 motor-electrical faults that LightGBM never saw in training
- **Robust:** LightGBM was cheaper than tuned alarms in all 12 re-simulated fleets
- **About ₹8.3 Cr saved** against tuned alarms over the 4.7-month test window (illustrative cost assumptions)

> The simulator and the features were written by the same person, so these results are an upper bound on what real plant data would give. The notebook proves the method; the numbers would need confirming on real data.

## Run
Open `JK_Cement_Predictive_Maintenance.ipynb` in Google Colab → *Runtime → Run all* (about 2–4 minutes).

## Tech
Python · LightGBM · scikit-learn (isolation forest, logistic regression) · SHAP · pandas
