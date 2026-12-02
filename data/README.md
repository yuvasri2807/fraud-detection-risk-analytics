\# Dataset Information



\## Credit Card Fraud Detection Dataset



\*\*Source:\*\* \[Kaggle – Credit Card Fraud Detection](https://www.kaggle.com/mlg-ulb/creditcardfraud)



\### Dataset Overview



This project uses a real-world credit card transaction dataset containing 284,807 transactions made by European cardholders over two days in September 2013.



\### Dataset Details



\- Total transactions: 284,807

\- Total features: 30 input features

\- Target column: `Class`

\- Genuine transactions (`Class = 0`): 284,315

\- Fraudulent transactions (`Class = 1`): 492

\- Missing values: 0

\- Duplicate records: 1,081



\### Important Columns



| Column | Description |

|---|---|

| Time | Seconds elapsed between each transaction and the first transaction |

| V1–V28 | Anonymized numerical transaction features |

| Amount | Transaction amount |

| Class | Target variable (0 = Genuine, 1 = Fraud) |



\### Data Quality Observations



\- The dataset contains no missing values.

\- The dataset has an imbalanced target variable.

\- Exact duplicate records were identified during exploratory analysis.

\- The original dataset is preserved without modification.



\### Exploratory Data Analysis



The following analyses were performed:



1\. Dataset structure and statistical summary.

2\. Missing-value analysis.

3\. Duplicate-record analysis.

4\. Transaction amount comparison.

5\. Feature correlation analysis.

6\. Correlation heatmap visualization.



\### Important Note



Due to the highly imbalanced nature of the dataset, model evaluation will focus on precision, recall, F1-score and Precision-Recall AUC rather than accuracy alone.

