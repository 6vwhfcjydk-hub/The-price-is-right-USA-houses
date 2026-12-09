# The Price Is Right | US house price prediction

How well can a home's price be predicted from its location, size and a few listing details? This project cleans a 2.2-million-row US real estate dataset, compares a linear baseline against gradient-boosted trees, analyses where the best model goes wrong, and serves it through a FastAPI service with a Streamlit front end.

**Headline result:** the tuned XGBoost model predicts held-out home prices with an average error of about **$60k**, and half its predictions are within **$40k**. That is about 44% less error than the linear baseline ($106k).

---

## Quick start

1. Clone the repo and unzip `data.zip` and `model.zip` into the project folder.
2. Install the requirements:
   ```
   pip install -r requirements.txt
   ```
3. Start the API:
   ```
   uvicorn XGB_API:app --reload
   ```
4. In a second terminal, start the app:
   ```
   streamlit run Streamlit_app.py
   ```
5. Open the link Streamlit prints (usually http://localhost:8501).

---

## Project files

Run in this order to reproduce the project from the raw data:

| Step | File | What it does |
|---|---|---|
| 1 | `EDA_House_Price.ipynb` | Cleans `Data.csv`, explores it and writes `Data_cleaned.csv` |
| 2 | `Linear_Regression.py` | Fits the linear baseline and saves `linear_onehot.joblib` |
| 3 | `XGBoost_model.py` | Tunes XGBoost with cross-validation on the training set |
| 4 | `ML_Test_XGB.py` | Trains the final XGBoost model, scores it on the test set, saves `XGB_House_Regression.ubj` |
| 5 | `CatBoost_Model.py`, `ML_Test_Catboost.py` | Tunes and tests CatBoost for comparison |
| 6 | `EDA_of_model_error.ipynb` | Analyses where the linear and XGBoost models make errors |
| 7 | `XGB_API.py`, `Streamlit_app.py` | Serves the model and provides the web form |

---

## Data

**Source:** [USA Real Estate Dataset](https://www.kaggle.com/datasets/ahmedshahriarsakib/usa-real-estate-dataset) (Shahriar Sakib, Kaggle, 2024). The raw file has 2,226,382 listings.

**Cleaning steps**, in order:

1. **Dropped `brokered_by` and `street`.** Both are anonymised IDs with no usable meaning.
2. **Kept the 50 states and Washington, DC.** Puerto Rico, Guam and the US Virgin Islands (US territories) and New Brunswick (a Canadian province) were removed, since their markets differ from the mainland US.
3. **Dropped rows with missing values.** About half the rows were lost here. Rows were dropped due to not knowing what the missing values represented
4. **Dropped exact duplicate rows.**
5. **Kept a typical residential range:** $100k–$1M, at most 7 bedrooms and 7 bathrooms, at most 5,000 sq ft of living space, under 10 acres of land, and dates from 2010 to mid-2022. The raw data contains clear errors (a 444-bedroom home, a $515M listing), and very expensive or very large homes behave too differently to model well alongside typical ones.

**Result:** 787,093 homes.

**Features used:** city, state, listing status (for sale or sold), bedrooms, bathrooms, house size (sq ft), lot size (acres), and `num_years`.

`num_years` is the `prev_sold_date` column converted into a decimal year (for example, 2014-06-25 becomes about 2014.5), so the model can treat it as a number. Zip code was dropped because the dataset gives no documentation on how it was encoded.

---

## Exploratory data analysis

- **House size and bathrooms track price most closely** (correlations of 0.44 and 0.43). Bedrooms are weaker (0.27), and lot size and date are close to zero (0.04 and −0.02).
- **Location matters most.** State alone accounts for about 27% of the variation in price, and city for about 46% (η² from ANOVA).
- **For-sale and sold homes are priced almost the same.** The difference is statistically detectable with this many rows, but small: about $7k, a negligible effect size (Cohen's d = 0.03).

**Feature ideas tested:** a living-area-to-lot ratio (`liv_area`) did not improve cross-validated error, so it was dropped. Adding `num_years` did improve it.

---

## Modelling

1. **Split.** 70% of rows for training, 30% held out for testing (random seed 42). The test set was only used for final scoring and error analysis.
2. **Linear baseline.** Ridge regression (α = 10) with one-hot encoded state, status and city. City is combined with state (`city_state`) because names such as Springfield exist in many states.
3. **XGBoost.** Uses its built-in handling of categorical features. Tuned with randomized search and 3-fold cross-validation on the training set only. Final settings: learning rate 0.05, max depth 8, 2,400 trees, min child weight 11, L2 regularisation (`reg_lambda`) 85, no row subsampling.
4. **CatBoost.** Tuned the same way for comparison.

---

## Results

On the held-out test set (236,128 homes):

| Model | Average error (MAE) | Median error | RMSE |
|---|---:|---:|---:|
| Linear baseline (Ridge) | $105,539 | $80,804 | $141,150 |
| CatBoost | $62,313 | $43,002 | $89,679 |
| **XGBoost** | **$59,549** | **$40,325** | **$86,726** |

- **MAE** is how many dollars off the average prediction is.
- **Median error** describes a typical prediction: half are closer than this.
- **RMSE** gives extra weight to the biggest misses.

CatBoost was tuned without lot size and scored on MAE, while XGBoost was tuned with lot size on squared error, so the two are not a perfectly like-for-like comparison.

---

## Where the model goes wrong

Errors were compared across bedroom and bathroom counts on the test set.

| Bedrooms | XGBoost average error | Linear average error |
|---|---:|---:|
| 1 | $67k | $126k |
| 2 | $59k | $110k |
| 3 | $55k | $98k |
| 4 | $63k | $109k |
| 5 | $75k | $123k |
| 6 | $84k | $145k |
| 7 | $98k | $164k |

- **XGBoost is most accurate on 3-bedroom homes**, the most common type in the data. Error rises for larger homes, and 7-bedroom homes are a small group (about 500 test homes), so the model has few examples to learn from.
- **The linear model misses by roughly twice as much in every group**, so XGBoost's advantage holds across all home sizes.
- **Bedroom count is not the main driver of error.** It explains only about 1% of the variation in XGBoost's errors (bathrooms about 3%), so most of the model's misses come from factors it cannot see, such as a home's condition or exact neighbourhood.

**In practice:** treat predictions for homes with 6 or more bedrooms as less reliable.

---

## Web app
!["Streamlit form"](image.png)
A Streamlit form lets anyone get a price estimate without touching the code. Enter a home's state, city, status, bedrooms, bathrooms, living area, lot size and date, and the app returns the model's predicted price.

**How it works:** the form sends the inputs to a FastAPI service (`XGB_API.py`), which loads the saved XGBoost model and returns a prediction. Keeping the model behind an API separates the interface from the model, so either can be changed without touching the other.

**Scope:** the model only learned from homes priced $100k–$1M, with up to 7 bedrooms and bathrooms, sold or listed between 2010 and mid-2022. Inputs outside that range still return a number, but it shouldn't be trusted.

---

## Limitations

- **Covers previously sold homes only.** Land listings and never-sold homes were removed during cleaning.
- **`num_years` means slightly different things by status.** For sold homes it is the sale date; for homes currently for sale, it is the date they last sold.
- **The split is random by row, not by house.** If the same home was listed more than once with different details, it can appear in both the training and test sets, which may make the test error slightly optimistic.
- **Prices are from 2010 to mid-2022** and are not adjusted for inflation or later market changes.

---

## Future directions

- **Add zip code** as a feature to capture neighbourhood-level differences that city alone misses.
- **Split by house** so no home appears in both training and test sets.
- **Try predicting log(price)**, which may reduce percentage error on cheaper homes.
- **Compare CatBoost and XGBoost house by house** and test whether averaging them improves accuracy.
- **Deploy the app publicly** so it can be used without running anything locally.

---

## Acknowledgements

Data: Shahriar Sakib, A. (2024). *USA Real Estate Dataset*. Kaggle. Retrieved November 27, 2026, from https://www.kaggle.com/datasets/ahmedshahriarsakib/usa-real-estate-dataset

Claude was used for advice and corrections during this project.
