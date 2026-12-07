# Predicting Bank Customer Churn: A Comparative Study of Machine Learning and Deep Learning Models

![Python](https://shields.io)
![Scikit-Learn](https://shields.io)
![TensorFlow](https://shields.io)
![Jupyter](https://shields.io)

## Project Overview
Customer churn—when existing clients stop doing business with a bank—directly erodes recurring revenue and profitability. Because acquiring a new customer costs significantly more than retaining an existing one, banks need proactive tools to identify at-risk clients before they close their accounts.

This project builds, evaluates, and compares supervised **Machine Learning (Random Forest)** and **Deep Learning (Artificial Neural Network)** models to predict retail banking customer attrition and uncover actionable retention strategies.

---

## Dataset
* **Source:** `Churn_Modelling.csv` (Retail Banking Customer Churn Benchmark Dataset)
* **Size & Structure:** 10,000 customer records across 14 structured columns with zero missing values or duplicate customer IDs.
* **Target Variable:** `Exited` (`0` = Retained [79.6%], `1` = Churned [20.4%])
* **Key Features:**
  * **Demographics:** `Age`, `Geography` (France, Spain, Germany), `Gender`
  * **Account & Behavioral Metrics:** `CreditScore`, `Tenure`, `Balance`, `NumOfProducts`, `HasCrCard`, `IsActiveMember`, `EstimatedSalary`
  * *(Identifiers `RowNumber`, `CustomerId`, and `Surname` were removed prior to modeling.)*

---

## Methodology & Workflow
1. **Exploratory Data Analysis (EDA):** Analyzed class imbalance, feature distributions, outliers, and correlations across demographics and banking behavior.
2. **Leak-Free Data Preprocessing:**
   * One-hot encoded categorical variables (`Geography`, `Gender`) with `drop_first=True`.
   * Split data using stratified sampling into **70% Training (7,000)**, **15% Validation (1,500)**, and **15% Testing (1,500)** sets.
   * Fitted `StandardScaler` exclusively on the training set before transforming validation and test splits to prevent data leakage.
3. **Traditional Machine Learning (Random Forest):** Trained a `RandomForestClassifier` with `class_weight='balanced'` to address the ~80/20 churn imbalance.
4. **Deep Learning (TensorFlow / Keras ANN):** Built a feedforward neural network (`Input(11) -> Dense(32, ReLU) -> Dropout(0.2) -> Dense(16, ReLU) -> Dropout(0.2) -> Dense(1, Sigmoid)`) trained with `Adam`, `binary_crossentropy`, balanced class weights, and `EarlyStopping`.
5. **Hyperparameter Optimization (`GridSearchCV`):** Performed 5-fold cross-validated grid search across 72 parameter combinations (`n_estimators`, `max_depth`, `min_samples_split`, `max_features`) optimizing for `ROC-AUC`.

---

## Key Results & Model Comparison (Unseen Test Set)

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline Random Forest (`class_weight='balanced'`)** | **0.8313** | **0.5660** | **0.7311** | **0.6381** | **0.8696** |
| **Tuned Random Forest (`GridSearchCV`)** | 0.8307 | 0.5656 | 0.7213 | 0.6340 | 0.8690 |
| **Artificial Neural Network (Keras ANN)** | ~0.80–0.83 | ~0.52–0.56 | ~0.71–0.74 | ~0.61–0.64 | ~0.85–0.86 |

### Key Takeaways
* **Best Overall Model:** The **Baseline Random Forest Classifier** achieved the strongest generalization on the unseen test set (**ROC-AUC = `0.8696`**, **Recall = `73.11%`**), successfully flagging nearly 3 out of 4 actual churners while providing clear feature importance rankings.
* **Primary Churn Drivers:** `Age` (median age 45 for churners vs. 36 for retained), `NumOfProducts` (sharp churn spikes among customers holding 3–4 products), `Geography` (Germany exhibits ~32% churn vs. ~16% in France/Spain), `Balance`, and `IsActiveMember`.

---

## Business Recommendations
1. **Proactive Retention Outreach:** Score active accounts monthly and prioritize high-balance, inactive customers over age 40 for relationship-manager outreach or loyalty fee waivers.
2. **Audit Multi-Product Bundles:** Investigate friction points, hidden fees, or poor product fit causing customers with 3–4 products to exit at high rates.
3. **Regional Strategy Review in Germany:** Benchmark competitor rates and service quality in the German market to close its double-digit churn gap.

---

## How to Run
1. Clone this repository:
   ```bash
   git clone https://github.com<your-username>/<your-repo-name>.git
   cd <your-repo-name>
   ```
2. Install required libraries:
   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn tensorflow jupyter
   ```
3. Place `Churn_Modelling.csv` in the project directory and run the Jupyter Notebook cells sequentially.

---

**Keywords:** `Machine Learning` • `Deep Learning` • `Customer Churn Prediction` • `Banking Analytics` • `Random Forest` • `Artificial Neural Networks (ANN
)` • `TensorFlow` • `Keras` • `Scikit-Learn` • `EDA` • `GridSearchCV` • `Python`
