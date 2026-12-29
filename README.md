# Fake News Detection System Using NLP & Machine Learning

## Project Overview

The Fake News Detection System is a machine learning-based application that classifies news articles as **Fake News** or **Real News** using Natural Language Processing (NLP).

The system processes textual news content, extracts important features using TF-IDF vectorization, and applies machine learning classification algorithms to identify potentially misleading information.

A Streamlit web application allows users to enter news articles and receive instant predictions.

## Problem Statement

The spread of fake news and misleading information has become a major challenge in digital media. Manually verifying every news article can be time-consuming and difficult. This project aims to develop an automated machine learning system that analyzes news articles and classifies them as Fake or Real. It uses NLP techniques and machine learning algorithms to support faster identification of potentially misleading news content.

## Features

- News article classification into Fake News and Real News.
- Text preprocessing and cleaning.
- Removal of URLs, HTML tags, punctuation, and special characters.
- English stopword removal and text lemmatization.
- Exploratory Data Analysis (EDA) with visualizations.
- TF-IDF feature extraction.
- Training and comparison of three machine learning models.
- Model evaluation using accuracy, precision, recall, F1-score, and confusion matrices.
- Best-performing model saved using Joblib.
- Interactive Streamlit web application.
- Instant predictions through a simple text input interface.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Manipulation | Pandas, NumPy |
| Data Visualization | Matplotlib, Seaborn |
| Natural Language Processing | NLTK |
| Feature Extraction | TF-IDF |
| Machine Learning | Scikit-learn |
| Model Persistence | Joblib |
| Web Application | Streamlit |
| Development Environment | Jupyter Notebook, VS Code |

## Dataset

**Dataset Name:** Real and Fake News Dataset

**Source:** Kaggle

[Download Real and Fake News Dataset](https://www.kaggle.com/datasets/mucahiddemircan/real-and-fake-news-dataset)

The dataset contains news articles with two columns:

- `text`: News article content.
- `label`: Target category of the news article.

**Label Mapping:**

| Label | Category |
|---|---|
| 0 | Fake News |
| 1 | Real News |

**Dataset Information:**

- Original records: 45,757
- Records after preprocessing: 45,752
- Input features: News article text
- Target variable: Label

**Note:** The dataset file is not included in this repository because of its large file size. Download the dataset from the Kaggle link above and place `news.csv` inside the `data` folder.

Expected dataset location:

`data/news.csv`

## Machine Learning Workflow

### 1. Data Understanding

- Loaded and inspected the dataset.
- Checked dataset dimensions, columns, and data types.
- Identified missing values and duplicate records.
- Analyzed Fake and Real news distribution.
- Examined news article lengths and frequently occurring words.

### 2. Text Preprocessing

Applied the following preprocessing operations:

- Converted text into lowercase.
- Removed URLs and HTML tags.
- Removed punctuation and special characters.
- Removed extra whitespace.
- Removed empty text records.
- Removed English stopwords using NLTK.
- Applied WordNet lemmatization.

The final preprocessed text was used for feature extraction and model training.

### 3. Exploratory Data Analysis (EDA)

Performed EDA to understand the dataset and identify text patterns using:

- Fake vs Real News Distribution.
- News Article Length Distribution.
- Article Length Comparison by News Label.
- Overall Word Frequency Analysis.
- Most Common Words in Fake News.
- Most Common Words in Real News.
- Word Cloud Visualization.

### 4. TF-IDF Feature Extraction

Used `TfidfVectorizer` to convert preprocessed news articles into numerical features.

- Maximum features: 5,000
- Training samples: 36,601
- Testing samples: 9,151

The vectorizer was fitted only on training data to prevent data leakage.

### 5. Model Training

Trained and evaluated three machine learning classification algorithms:

1. Logistic Regression
2. Multinomial Naive Bayes
3. Linear Support Vector Machine (SVM)

The dataset was divided into 80% training and 20% testing data using a stratified split.

### 6. Model Evaluation

Evaluated the trained models using:

- Accuracy
- Precision
- Recall
- F1-score
- Classification Reports
- Confusion Matrices

## Model Performance Comparison

The following results were obtained on the testing dataset:

| Model | Accuracy | Precision | Recall | F1-Score |
|---|---:|---:|---:|---:|
| Logistic Regression | 97.17% | 97.22% | 97.12% | 97.17% |
| Multinomial Naive Bayes | 90.84% | 91.39% | 90.20% | 90.79% |
| Linear SVM | **97.99%** | **97.85%** | **98.14%** | **97.99%** |

*Precision, recall, and F1-score in this comparison use Real News (label 1) as the positive class.*

### Best Performing Model

**Linear Support Vector Machine (SVM)** achieved the best overall performance among the three trained models.

- Accuracy: 97.99%
- Precision: 97.85%
- Recall: 98.14%
- F1-score: 97.99%

Based on these evaluation results, Linear SVM was selected as the final classification model.

### Confusion Matrix Results

The confusion matrices use the following label order: Fake News (0), Real News (1).

**Logistic Regression**

| | Predicted Fake | Predicted Real |
|---|---:|---:|
| Actual Fake | 4,444 | 127 |
| Actual Real | 132 | 4,448 |

**Multinomial Naive Bayes**

| | Predicted Fake | Predicted Real |
|---|---:|---:|
| Actual Fake | 4,182 | 389 |
| Actual Real | 449 | 4,131 |

**Linear SVM**

| | Predicted Fake | Predicted Real |
|---|---:|---:|
| Actual Fake | 4,472 | 99 |
| Actual Real | 85 | 4,495 |

## Model Saving

The best-performing Linear SVM model and fitted TF-IDF vectorizer were saved using Joblib.

Saved files:

- `models/best_model.pkl`
- `models/tfidf_vectorizer.pkl`

These files are loaded by the Streamlit application to generate predictions.

## Streamlit Web Application

The project includes an interactive Streamlit application where users can:

1. Enter or paste a news article.
2. Click the **Detect News** button.
3. Receive a classification result.

The application displays:

- **FAKE NEWS DETECTED** for Fake News predictions.
- **REAL NEWS DETECTED** for Real News predictions.

## Project Structure

```text
fake-news-detection-system/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── models/
│   ├── best_model.pkl
│   └── tfidf_vectorizer.pkl
│
├── data/
│   └── news.csv
│
└── notebooks/
    └── fake_news_detection.ipynb
```

**Note:** `news.csv` is not committed to GitHub because of its large size. The dataset can be downloaded using the Kaggle source provided above.

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/sajid-ahmed2816/fake_news_detection_system
```

### 2. Navigate to the Project Directory

```bash
cd fake-news-detection-system
```

### 3. Install Required Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit Application

```bash
streamlit run app.py
```

The application will open in your default browser.

## Live Demo

**Streamlit App:** [Add deployed Streamlit application URL here]

## GitHub Repository

**Source Code:** https://github.com/sajid-ahmed2816/fake_news_detection_system

## Disclaimer

This application provides machine learning-based predictions using patterns learned from the available dataset. Its predictions should not be treated as definitive verification of news authenticity. Users should independently verify important information through reliable sources.