# Tata Play Subscriber Retention and Support Copilot

## 1. Project Overview

The Tata Play Subscriber Retention and Support Copilot is a data analytics and machine learning project designed to analyse subscriber behaviour, predict customer churn, identify customer segments, estimate recharge spending, and support customer service operations.

The project uses Python, Pandas, SQL, and machine learning techniques to generate insights that can help improve customer retention and support decision-making.

## 2. Project Objectives

The main objectives of this project are:

- Clean and prepare subscriber and recharge datasets.
- Analyse subscriber behaviour and recharge patterns.
- Store and query cleaned data using SQLite.
- Build machine learning models to predict customer churn.
- Segment customers based on their behaviour.
- Predict customer spending.
- Identify customers who need retention attention.
- Classify and extract information from customer support tickets.
- Build a retrieval-augmented generation (RAG) support workflow.

## 3. Project Structure

The repository is organised into the following folders and files:

```text
Tata-Play-Retention-Copilot/
│
├── data/
│   ├── data/
│   │   └── clean/
│   │       ├── plans.csv
│   │       ├── recharges.csv
│   │       └── subscribers.csv
│   │
│   ├── outputs/
│   │   └── .gitkeep
│   │
│   └── tataplay.db
│
├── outputs/
│   ├── churn_model.joblib
│   ├── rag_eval.csv
│   ├── retention_briefs.jsonl
│   ├── retention_priority.csv
│   ├── segments.csv
│   ├── spend_model.joblib
│   ├── test_scores.csv
│   ├── ticket_classification.csv
│   └── ticket_extractions.jsonl
│
├── part_a/
│   └── __init__.py
│
├── part_b/
│   ├── __init__.py
│   ├── evaluate_model.py
│   ├── model_features.py
│   └── train_model.py
│
├── part_c/
│   ├── __init__.py
│   ├── revenue_prediction.py
│   └── segmentation.py
│
├── part_d/
│   ├── __init__.py
│   ├── copilot.py
│   ├── llm_client.py
│   ├── rag_system.py
│   ├── ticket_classifier.py
│   └── ticket_extraction.py
│
├── sql/
│   ├── data/
│   │   ├── data.gitkeep
│   │   └── outputs/
│   └── queries.sql
│
├── __init__.py
├── generate_data.py
├── mock_llm.py
├── placeholder
├── requirements.txt
└── README.md
```

## 4. Project Modules

### Part A – Data Cleaning and SQL Analysis

This part focuses on preparing the subscriber and recharge datasets for analysis.

Key activities:

- Inspecting the raw datasets.
- Identifying duplicate records.
- Handling missing values.
- Correcting inconsistent values.
- Cleaning subscriber and recharge information.
- Storing cleaned data in an SQLite database.
- Performing SQL-based analysis.

Relevant files and data:

- `data/data/clean/subscribers.csv`
- `data/data/clean/recharges.csv`
- `data/data/clean/plans.csv`
- `data/tataplay.db`
- `sql/queries.sql`

### Part B – Customer Churn Prediction

This part focuses on predicting which subscribers are likely to churn.

Key activities:

- Preparing model features.
- Splitting data into training, validation, and test sets.
- Building machine learning pipelines.
- Training churn prediction models.
- Evaluating model performance.
- Generating churn probability scores.

Relevant files:

- `part_b/model_features.py`
- `part_b/train_model.py`
- `part_b/evaluate_model.py`

### Part C – Customer Segmentation and Revenue Prediction

This part focuses on understanding customer groups and estimating customer spending.

Key activities:

- Grouping subscribers into meaningful customer segments.
- Analysing customer behaviour.
- Building spending prediction models.
- Identifying revenue-at-risk opportunities.
- Supporting retention prioritisation.

Relevant files:

- `part_c/segmentation.py`
- `part_c/revenue_prediction.py`

### Part D – Retention and Support Copilot

This part focuses on customer support ticket processing and retention assistance.

Key activities:

- Classifying customer support tickets.
- Extracting useful information from tickets.
- Using language model workflows.
- Implementing retrieval-augmented generation (RAG).
- Generating retention briefs.
- Evaluating RAG performance.

Relevant files:

- `part_d/copilot.py`
- `part_d/llm_client.py`
- `part_d/rag_system.py`
- `part_d/ticket_classifier.py`
- `part_d/ticket_extraction.py`
- `mock_llm.py`

## 5. Technologies Used

- **Python** – Main programming language.
- **Pandas** – Data cleaning and manipulation.
- **NumPy** – Numerical operations.
- **Scikit-learn** – Machine learning and model evaluation.
- **SQLite** – Database management and SQL analysis.
- **Joblib** – Saving trained machine learning models.
- **RAG** – Retrieval-augmented generation workflow.
- **LLM** – Language model-based support processing.

## 6. Installation and Setup

### Step 1: Clone the repository

```bash
git clone https://github.com/harshaoduri9/Tata-Play-Retention-Copilot.git
```

### Step 2: Open the project folder

```bash
cd Tata-Play-Retention-Copilot
```

### Step 3: Install dependencies

```bash
pip install -r requirements.txt
```

## 7. Project Outputs

The generated project outputs are stored in the root `outputs/` folder.

| File | Description |
|---|---|
| `churn_model.joblib` | Trained customer churn prediction model |
| `test_scores.csv` | Customer churn prediction scores |
| `spend_model.joblib` | Trained customer spending prediction model |
| `segments.csv` | Customer segmentation results |
| `retention_priority.csv` | Customer retention priority results |
| `retention_briefs.jsonl` | Generated customer retention briefs |
| `ticket_classification.csv` | Customer support ticket classification results |
| `ticket_extractions.jsonl` | Extracted information from support tickets |
| `rag_eval.csv` | RAG evaluation results |

## 8. Expected Outcome

The project aims to demonstrate how data analytics, machine learning, and language model workflows can be combined to:

- Understand subscriber behaviour.
- Identify customers at risk of leaving.
- Support customer segmentation.
- Estimate customer spending.
- Prioritise retention activities.
- Improve customer support ticket processing.

## 9. Author

**Harsha Oduri**

Tata Play Subscriber Retention and Support Copilot – Machine Learning Project.

# Tata Play Subscriber Retention and Support Copilot

**GitHub Repository:** [View Project on GitHub](https://github.com/harshaoduri9/Tata-Play-Retention-Copilot)

A machine learning and data analytics project for subscriber churn prediction, customer segmentation, revenue prediction, and AI-powered customer support.
