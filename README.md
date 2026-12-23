# E-commerce Product Category Classification

**NLP for Business - Semester Project (Multiclass Text Classification and Deployment)**

- **Student:** Muhammad Mohib Manzoor (FA24-BBD-100)
- **Instructor:** Samawal Razi
- **Date:** 9 December 2026

## Links

- **Live app (Streamlit):** _add link after deployment_
- **GitHub repository:** _add link after uploading_
- **Dataset source (Kaggle):** https://www.kaggle.com/datasets/saurabhshahane/ecommerce-text-classification

## Project overview

This project classifies e-commerce products into four categories from their descriptions: **Books**, **Clothing & Accessories**, **Electronics** and **Household**. It covers preprocessing, model training, evaluation and deployment as a Streamlit web app.

## Dataset

- **Name:** E-commerce Text Classification (originally published on Zenodo, https://doi.org/10.5281/zenodo.3355823)
- **Size:** 50,425 rows, no header row
- **Input column:** `text` (second column)
- **Target column:** `label` (first column, 4 classes)
- 22,622 duplicate rows and 1 missing description were removed, leaving 27,802 products.
- After cleaning: Household 38%, Books 23%, Clothing & Accessories 20%, Electronics 19%.

## Method

1. **Preprocessing:** lowercasing, removing URLs, numbers and punctuation, removing stopwords, and lemmatization.
2. **Representation:** TF-IDF (up to 10,000 features, 1-2 word phrases), fitted on the training data only.
3. **Split:** 80% train / 20% test, stratified.
4. **Models:** Multinomial Naive Bayes, Logistic Regression and Linear SVM (Logistic Regression and SVM use balanced class weights; the SVM is calibrated to give probabilities).

## Results (test set)

| Model | Accuracy | Precision | Recall | F1 | Macro F1 |
|---|---|---|---|---|---|
| Multinomial Naive Bayes | 93.71% | 93.77% | 93.71% | 93.69% | 93.72% |
| Logistic Regression | 95.61% | 95.61% | 95.61% | 95.61% | 95.60% |
| **SVM (Linear)** | **95.63%** | **95.63%** | **95.63%** | **95.63%** | **95.62%** |

Precision, recall and F1 are weighted averages. **Best model: SVM (Linear)**, only marginally ahead of Logistic Regression.

## Files

| File | Description |
|---|---|
| `FA24-BBD-100(Mohib).ipynb` | Training notebook: EDA, preprocessing, models, evaluation, saving |
| `streamlit_app.ipynb` | Notebook that creates and launches the app |
| `app.py` | Streamlit web app |
| `model.pkl`, `vectorizer.pkl`, `label_info.pkl` | Saved best model, TF-IDF vectorizer and class names |
| `requirements.txt` | Python packages needed to run the app |
| `ecommerceDataset.csv` | Dataset |
| `model_comparison.csv` | Evaluation results table |

## How to run

1. Install the packages: `pip install -r requirements.txt`
2. To retrain: open the training notebook (keep the CSV in the same folder) and run all cells.
3. To run the app: `streamlit run app.py`
