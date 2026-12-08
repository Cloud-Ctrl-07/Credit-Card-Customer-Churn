# Credit Card Customer Churn — Causal Inference & Counterfactuals

## About This Project
This project was inspired by the research paper [arXiv:2208.10916](https://arxiv.org/pdf/2208.10916). Instead of trying to replicate the paper word-for-word, I built my own workflow around the same idea. A few libraries mentioned in the paper are discontinued or cause Python dependency conflicts in modern environments, so I switched to clean, working alternatives (`notears` + `pgmpy` instead of `causalnex`, paired with `dice-ml`).

I also chose not to compare multiple machine learning models here. The main focus was understanding **causal inference**—moving past correlation to see what actually drives churn and what realistic changes can prevent it. Causal inference is still a concept I am actively learning and wrapping my head around, so this notebook is my hands-on attempt to apply it step by step.

---

## Project Structure
- `churn.ipynb` — Full walkthrough: data cleaning, EDA, feature engineering, causal discovery, causal inference, modeling, and counterfactuals.
- `credit_card_churn.csv` — Credit card customer dataset (`10,127` rows, `23` columns; `83.9%` existing vs. `16.1%` churned).
- `notears/` — Local implementation of the NOTEARS causal discovery algorithm.

---

## Workflow & Key Findings

### 1. Data Cleaning & EDA
- Replaced `"Unknown"` values in `Education_Level`, `Marital_Status`, and `Income_Category` with `"Not Reported"` instead of dropping rows.
- Dropped `CLIENTNUM` (ID), the two pre-computed `Naive_Bayes_Classifier_*` columns (target leakage), and `Avg_Open_To_Buy` (`0.996` collinearity with `Credit_Limit`).
- EDA showed churners have lower transaction counts, lower Q4-to-Q1 activity ratios, lower revolving balances, more inactive months, and more bank contacts.

### 2. Causal Discovery (`notears`)
- Standardized the 30 encoded numeric features and ran `notears_linear` (`w_threshold=0.1`).
- Flipped backwards edges pointing out of `Attrition_Flag` so all causal arrows point toward the target (`Is DAG: True`).
- Identified 5 direct parents of `Attrition_Flag`: `Total_Trans_Ct`, `Months_Inactive_12_mon`, `Total_Revolving_Bal`, `Total_Ct_Chng_Q4_Q1`, and `Contacts_Count_12_mon`.

### 3. Causal Inference (`pgmpy`)
- Discretized continuous features into 3 buckets and fit a `DiscreteBayesianNetwork` to run `do()`-interventions (baseline churn: `14.04%`):
  - `Total_Trans_Ct`: High (`3.19%`) vs. Low (`29.64%`) — strongest causal lever.
  - `Months_Inactive_12_mon`: 1 month (`5.68%`) vs. 4 months (`24.81%`) — second strongest lever.
  - `Total_Revolving_Bal`: High (`9.11%`) vs. Zero (`27.03%`) — third strongest lever.
  - `Contacts_Count_12_mon`: 1 (`14.05%`) vs. 4 (`14.33%`) — showed minimal direct causal effect in the Bayesian Network despite strong correlation in EDA.

### 4. Churn Model & Counterfactuals (`dice-ml`)
- Trained a single balanced `RandomForestClassifier` (`0.9858` ROC-AUC; `0.86` precision and `0.84` recall on churned customers).
- Used `dice-ml` (`method="genetic"`) with demographics locked (`Customer_Age`, `Gender`, `Education_Level`, `Marital_Status`, `Income_Category`, etc.) to find minimal, actionable changes that flip a predicted churner (`1`) to stay (`0`)—mainly increasing `Total_Trans_Ct` and reducing `Months_Inactive_12_mon`.

---

## Tech Stack
- `pandas`, `numpy`, `matplotlib`, `seaborn`
- `notears`, `pgmpy`, `networkx`, `scipy`
- `scikit-learn`, `dice-ml`
