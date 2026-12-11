# Car-Price-Prediction-MSRP
Car Price Prediction using Machine Learning and Random Forest
# Car Price Prediction Using Machine Learning

## Project Overview
This project estimates the Manufacturer's Suggested Retail Price (MSRP) of a vehicle from its specifications. It follows the four-sprint structure in the project brief: data understanding and preprocessing, model building and evaluation, optimization and final model development, and deployment.

The final application uses a Random Forest Regressor and a Streamlit interface.

## Problem Statement
The automobile market includes a wide variety of cars with different specifications, brands, and features, making price estimation complex. Accurately predicting the Manufacturer's Suggested Retail Price (MSRP) is important for both buyers and sellers.

**Project question:** Can we predict the price of a car based on features such as engine specifications, fuel type, brand, and other attributes?

## Objective
Build a regression model that predicts a car's MSRP using its technical and categorical features.

## Business Impact
- Helps customers make informed purchasing decisions.
- Assists dealerships with pricing strategies.
- Enables competitive market analysis.
- Supports automotive companies in product positioning.
- Can support recommendation systems for car platforms.

## Dataset
- Dataset reference: [CAR_MSRP dataset](https://drive.google.com/file/d/1SCLI8Zg-y_18LJMRAppSGIkqDk4iXyFg/view?usp=sharing)
- File used: `car_MSRP.csv`
- Original size in the project notebook: **11,914 rows × 16 columns**
- The supplied project description documents 15 columns (14 input features and MSRP). The actual notebook dataset also contains `Market Category`, so it has 16 columns.
- Rows after duplicate removal: **11,199**
- Columns include make, model, year, fuel type, engine horsepower, cylinders, transmission, driven wheels, doors, market category, vehicle size, vehicle style, highway MPG, city MPG, popularity, and MSRP.
- The dataset's MSRP values are in **US dollars (USD)**.

## Column Information
The project description identifies these fields:

| Column | Meaning | Type / Role |
|---|---|---|
| Make | Car brand | Categorical |
| Model | Specific car model | Categorical |
| Year | Manufacturing year | Numerical |
| Engine Fuel Type | Fuel used by the car | Categorical |
| Engine HP | Engine horsepower | Numerical |
| Engine Cylinders | Number of engine cylinders | Numerical |
| Transmission Type | Transmission system | Categorical |
| Driven Wheels | Drivetrain type (FWD/RWD/AWD, etc.) | Categorical |
| Number of Doors | Number of doors | Numerical |
| Vehicle Size | Compact, Midsize, or Large | Categorical |
| Vehicle Style | Sedan, SUV, Coupe, Hatchback, etc. | Categorical |
| Highway MPG | Highway fuel efficiency | Numerical |
| City MPG | City fuel efficiency | Numerical |
| Popularity | Popularity score | Numerical |
| MSRP | Manufacturer's Suggested Retail Price | Continuous numerical target |

**Additional field in the notebook dataset:** `Market Category` is also present and was used in preprocessing and model input.

## Methodology — Four Sprints

### Sprint 1: Data Understanding & Preprocessing
1. Loaded the CSV dataset using Pandas.
2. Inspected the first and last rows, data types, descriptive statistics, missing values, and unique values.
3. Handled missing numeric values using median imputation and categorical values using mode imputation.
4. Removed duplicate rows and standardized column names to lowercase with underscores.
5. Performed univariate, bivariate, and multivariate EDA, including distributions, feature-to-target relationships, and correlation analysis.
6. Used the IQR method to identify potential outliers. The notebook retained plausible observations rather than indiscriminately deleting high-value vehicles.
7. Applied `log1p` transformations to MSRP, Highway MPG, and City MPG to reduce positive skew.
8. Encoded categorical variables using a vehicle-size mapping, one-hot encoding, frequency encoding for model, and MultiLabelBinarizer for market categories.
9. Split the data into training and testing sets (80:20) and fitted StandardScaler on the training data only in the final deployment workflow.

**Cleaning result:** 11,199 rows remained, with zero missing values and zero duplicate rows.

### Sprint 2: Model Building & Evaluation
Regression models evaluated in the notebook:
- Linear Regression
- Decision Tree Regressor
- Tuned Decision Tree Regressor (`max_depth=15`)
- Random Forest Regressor
- Gradient Boosting Regressor

The notebook's Sprint 2 comparison (MSRP in original dollar scale) recorded:

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Linear Regression | 8,635.63 | 17,971.76 | 0.9333 |
| Decision Tree | 309.69 | 8,777.47 | 0.9841 |
| Tuned Decision Tree | 273.44 | 8,022.45 | 0.9867 |
| Random Forest | 291.09 | 10,181.53 | 0.9786 |
| Gradient Boosting | 578.84 | 8,737.48 | 0.9842 |

These values are the notebook's recorded Sprint 2 experiment results. The training and testing scores were also compared to inspect overfitting.

### Sprint 3: Optimization & Final Model
Feature engineering created:
- `hp_per_cylinder`
- `highway_city_mpg_ratio`
- `avg_hp_by_cylinders`
- `car_age`
- `mpg_difference`

Correlation analysis was used to identify highly correlated features. Recursive Feature Elimination (RFE), using a Decision Tree Regressor, selected **30 features**.

GridSearchCV and RandomizedSearchCV were also attempted. In the notebook, those tuning experiments used a different target/feature setup from the final deployment workflow, and their recorded scores were lower. Therefore, their results should not be presented as the final deployed model's performance.

### Sprint 4: Deployment
The final deployment workflow:
1. Uses the selected 30 features.
2. Predicts `msrp_log`, created with `np.log1p(msrp)`.
3. Fits StandardScaler on the training set and transforms the test set.
4. Trains a Random Forest Regressor with `n_estimators=100`, `random_state=42`, and `n_jobs=-1`.
5. Saves the model, scaler, feature names, and preprocessing mappings as pickle files.
6. Loads the saved artifacts in `src/predict.py`.
7. Provides a user interface through `app/app.py` using Streamlit.
8. Converts the predicted log value back to the original MSRP scale with `np.expm1()`.

## Final Deployed Model Results
The final Sprint 4 training run recorded:

| Metric | Result |
|---|---:|
| Training R² | 0.99646 |
| Testing R² | 0.98901 |
| MAE | 0.07862 |
| RMSE | 0.11156 |

**Important:** MAE and RMSE above are measured on the log-transformed MSRP target (`msrp_log`), not directly in dollars. Do not interpret them as dollar errors.

The final model's feature-importance output ranked:
1. Year — 0.70718
2. Engine HP — 0.22730
3. Engine cylinders — 0.01130

## Streamlit Application
The Streamlit app accepts:
- Car brand and model
- Manufacturing year
- Engine horsepower and cylinders
- Number of doors and vehicle size
- Fuel type, transmission, driven wheels, and vehicle style
- Highway MPG, City MPG, and popularity
- Market category

A local test using the supplied Audi A6 example returned **$48,169.28 USD**. This is a model estimate, not a verified market quote.

## Project Structure
Arrange the repository in this structure before uploading:

```text
Car-Price-Prediction-ML/
├── data/
│   └── car_MSRP.csv
├── notebooks/
│   └── Car Price Prediction(MSRP)Project.ipynb
├── src/
│   └── predict.py
├── models/
│   ├── car_price_model.pkl
│   ├── car_price_scaler.pkl
│   ├── car_feature_names.pkl
│   ├── model_frequency_map.pkl
│   ├── market_encoder.pkl
│   └── vehicle_size_map.pkl
├── app/
│   └── app.py
├── requirements.txt
└── README.md
```

Keep only one copy of each model artifact in `models/`. Do not upload `.ipynb_checkpoints/`, `__pycache__/`, or `.pyc` files.

## How to Run Locally
1. Install Python.
2. Open a terminal in the project root.
3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Start the Streamlit app:

```bash
streamlit run app/app.py
```

## Requirements
The `requirements.txt` file should contain:

```text
streamlit
pandas
numpy
scikit-learn
```

For reproducible deployment, record and pin the exact library versions used to train and serialize the model before publishing the app.

## Limitations and Future Improvements
- Validate the final pipeline on a separate holdout dataset and consider cross-validation.
- Keep feature selection inside the training workflow to avoid information leakage.
- Revisit the hyperparameter-search workflow so it uses the same target, feature set, and evaluation split as the final model.
- Validate user-entered car combinations and handle unseen categories carefully.
- Confirm that cloud deployment uses compatible Python and scikit-learn versions for the saved pickle files.

## Conclusion
The project demonstrates an end-to-end regression workflow across the four requested sprints: data preparation, model comparison, feature engineering and selection, and a Streamlit prediction interface. The final local Streamlit test successfully returned a car price estimate.

## Author
Mohammad.Mariyambi
