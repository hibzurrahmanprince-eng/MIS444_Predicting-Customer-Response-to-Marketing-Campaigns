# Customer Campaign Response Prediction

Predicting which customers will respond to a marketing campaign, so that a business can target them instead of contacting everyone.

Course project for **MIS444: Predictive Analytics in Business**, BRAC University.

## Business Problem

Only about 15% of customers accept the campaign offer, so mass marketing wastes money. This is a **binary classification** problem: will a customer respond (1) or not (0)?

## Dataset

[Customer Personality Analysis (Kaggle)](https://www.kaggle.com/datasets/imakash3011/customer-personality-analysis): 2,240 customers and 29 columns covering demographics, spending, purchase channels and past campaigns.

The data file is not included here. Download `marketing_campaign.csv` from Kaggle.

## Workflow

1. **Preprocessing:** median imputation, removal of invalid rows, IQR capping of income and age, one-hot encoding and standard scaling
2. **Feature engineering:** tenure, age, number of children, total spend and past campaigns accepted
3. **Exploratory data analysis:** distributions, response rates by group and correlations
4. **Data split:** 50% training, 25% validation, 25% testing (stratified)
5. **Feature selection:** ANOVA F-test, Recursive Feature Elimination and Random Forest importance vote (28 to 17 features)
6. **Models:** Baseline, Logistic Regression, Decision Tree, KNN, Naive Bayes, Random Forest and Gradient Boosting
7. **Optimization:** gradient descent (written in NumPy), L2 regularization, grid search and a soft voting ensemble
8. **Evaluation:** accuracy, precision, recall, F1, ROC-AUC, confusion matrix, gains and lift

## Results

The final model, **Gradient Boosting**, was chosen on validation data.

| Metric | Test set |
|---|---|
| Accuracy | 88.4% (baseline: 85.1%) |
| Precision | 67.3% |
| Recall | 42.2% |
| F1 score | 0.519 |
| ROC-AUC | 0.898 |

Validation accuracy was 90.5%. Training accuracy was 97.5%, which shows some overfitting. The voting ensemble scored higher on the test set (89.6%), but the final model was not changed after testing.

## Key Insights

- Customers who accepted earlier campaigns are much more likely to respond.
- Recent buyers and long-standing customers respond more.
- Customers who are single or have no children respond more.
- Contacting the top 20% of customers reaches about 71% of responders.

### Campaign profit on the test set

Assumes a contact cost of 3 and revenue of 11 per response (from the dataset's `Z_CostContact` and `Z_Revenue` columns).

| Strategy | Customers contacted | Profit |
|---|---|---|
| Contact everyone | 559 | -764 |
| Model, cutoff 0.27 | 84 | 287 |

## How to Run

**Google Colab**

1. Open `MIS444_Campaign_Response_Final.ipynb` in Colab.
2. Upload `marketing_campaign.csv` using the Files panel.
3. Select **Runtime → Run all**.

**Locally**

```bash
pip install numpy pandas matplotlib seaborn scikit-learn jupyter
jupyter notebook MIS444_Campaign_Response_Final.ipynb
```

Place `marketing_campaign.csv` in the same folder as the notebook. Results may differ slightly between library versions.

## Tools

Python, NumPy, pandas, Matplotlib, Seaborn and scikit-learn

## Limitations

- The data comes from one company, with customers enrolled from 2012 to 2014.
- The test set contains only 83 responders, so small differences between models are not reliable.
- The dataset does not say whether spending and recency were recorded before the last campaign.
- The results show associations, not causes.

## Author

**[Your Name]**
BBA (Marketing, Minor in MIS), BRAC University
