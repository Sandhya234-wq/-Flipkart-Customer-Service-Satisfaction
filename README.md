# -Flipkart-Customer-Service-Satisfaction
FlipSatisfy is a machine learning project designed to predict whether a Flipkart customer is Satisfied or Dissatisfied based on their support interaction details. The model uses historical customer support data to classify satisfaction levels and provide actionable insights for improving customer service.

# FlipSatisfy: Customer Satisfaction Classification for Flipkart Support Interactions

## Table of Contents
- [Project Overview](#project-overview)
- [Skills & Takeaways](#skills--takeaways)
- [Domain](#domain)
- [Problem Statement](#problem-statement)
- [Business Use Cases](#business-use-cases)
- [Approach](#approach)
  - [Data Understanding & Exploration](#data-understanding--exploration)
  - [Data Preprocessing](#data-preprocessing)
  - [Feature Engineering](#feature-engineering)
  - [Model Selection & Training](#model-selection--training)
- [Results](#results)
- [Project Evaluation Metrics](#project-evaluation-metrics)
- [Technical Stack](#technical-stack)
- [Dataset](#dataset)
- [Model Saving & Deployment](#model-saving--deployment)

---

## Project Overview
FlipSatisfy is a **Customer Satisfaction Classification project** for Flipkart support interactions. The goal is to predict whether a customer will be **satisfied or dissatisfied** with a support interaction using historical data. This model helps Flipkart enhance customer experience, optimize processes, and proactively improve agent performance.

---

## Skills & Takeaways
- Data Preprocessing  
- Feature Engineering  
- Binary Classification  
- Model Evaluation & Comparison  
- Insight Extraction for Business Impact  
- Visualization and Reporting  

---

## Domain
**E-commerce / Customer Experience Analytics / Machine Learning**

---

## Problem Statement
In the era of customer experience, Flipkart aims to **enhance its support quality** by predicting customer satisfaction levels based on interaction data.  

Using a dataset with customer feedback, interaction logs, support channel info, and CSAT scores, this project seeks to:
- Improve agent performance proactively  
- Identify process optimization opportunities  
- Personalize customer service experiences  
- Boost overall CSAT metrics  

The classification model serves as a **decision-making tool** for Flipkart’s customer support strategy.

---

## Business Use Cases
1. **Customer Feedback Routing** – Automatically classify feedback to prioritize issues.  
2. **Support Quality Analytics** – Track satisfaction trends across teams and channels.  
3. **Proactive Support Systems** – Detect dissatisfaction early to trigger escalation or outreach.  
4. **Agent Performance Evaluation** – Use satisfaction classification as a quality metric.  
5. **Smart CRM Integration** – Adapt customer service dynamically based on past trends.

---

## Approach

### Data Understanding & Exploration
- Load Flipkart customer support dataset including interactions, channels, and satisfaction labels.  
- Explore and visualize:
  - Class distribution (Satisfied vs Dissatisfied)  
  - Sample feedback entries and metadata  
  - Dataset size, imbalance, and noisy features

### Data Preprocessing
- Handle missing values via imputation or row/column removal  
- Detect and address outliers in numerical features  
- Remove duplicates for data integrity  
- Normalize/standardize continuous features (e.g., response time, resolution duration)

### Feature Engineering
- Extract textual **sentiment scores** from feedback comments  
- Encode categorical features (support team, channel, product type)  
- Dimensionality reduction via PCA or feature selection  
- Encode satisfaction labels (binary: 0 = Dissatisfied, 1 = Satisfied)

### Model Selection & Training
- Train and compare multiple classification models:
  - Logistic Regression  
  - Decision Tree  
  - Random Forest  
  - K-Nearest Neighbors  
  - Support Vector Machine  
  - Gradient Boosting Classifier  
  - XGBoost  

- Pipelines include preprocessing + model for reproducibility

---

## Results
- Benchmarked traditional ML models for customer satisfaction prediction  
- Identified key drivers affecting satisfaction  
- Generated actionable insights for support performance  
- Produced visual reports showing model behavior and performance

---

## Project Evaluation Metrics
- **Accuracy**  
- **Precision, Recall, F1-score**  
- **Confusion Matrix**  
- Optional: ROC-AUC for probabilistic outputs

---

## Technical Stack
- **Python**  
- **Pandas, NumPy**  
- **Scikit-learn**  
- **Matplotlib / Seaborn**  
- Optional NLP: TextBlob, NLTK, Transformers  
- **Joblib** for model saving

---

## Dataset
Dataset includes columns like:  
`channel_name, category, Sub-category, Customer Remarks, Customer_City, Product_category, Item_price, connected_handling_time, Agent_name, Supervisor, Manager, Tenure Bucket, Agent Shift, CSAT Score, satisfaction`  

[Dataset Link](https://drive.google.com/drive/folders/11gmUIC1fmoEy9Oz8VbmWp5p0fHWpx_d5?usp=share_link)

---

## Model Saving & Deployment
- Trained pipelines stored in a dictionary  
- Best model selected using **F1-Score**  
- Saved with Joblib:
```python
from pathlib import Path
import joblib

best_pipe = trained_pipelines[best_name]
out_model_path = Path("FlipSatisfy_best_model.joblib")
joblib.dump(best_pipe, out_model_path)
print("Saved best model to", out_model_path)
