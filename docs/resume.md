# Resume lines (every figure from reports/metrics.json, reports/analysis.json, reports/cleaning_log.json)

- Built an end-to-end residual value system for used luxury cars in India on 1,140 cleaned CarDekho
  listings (from 15,411 raw rows; 167 duplicates removed before splitting), with a DuckDB SQL layer,
  scikit-learn pipelines, a 7-endpoint FastAPI service and a 14-page Streamlit app
  (valuation, listing checks, budget finder, ownership cost with loan EMI, upgrade planner, price map,
  a price-guessing game against the model, PDF reports and shareable links).
- Compared a median baseline, Ridge, Random Forest and Optuna-tuned XGBoost with a pre-set rule; XGBoost's
  7.8% validation gain was not statistically clear, so shipped the simpler Ridge model:
  test MAE ₹4.47 lakh, median absolute error 15.1%, R² 0.87 on 172 held-out listings.
- Added 80% conformal price ranges and reported their real test shortfall (72.7%); diagnosed it
  with a non-test cross-validation study and switched to price-banded ranges (80.7% coverage in CV,
  11% narrower). Plus SHAP
  explanations for every prediction.
- Estimated brand value retention controlling for model, km and specification: Land Rover holds value best: about 6.7% lower asking price per extra year of age vs 15.8% for Porsche.
