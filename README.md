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

- `data/data/clean/sub
