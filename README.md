# Tata Play Subscriber Retention and Support Copilot

## Project Overview

Tata Play Retention Copilot is a data science and machine learning project that analyses subscriber and recharge data to understand customer behaviour, predict churn, identify customer segments, estimate recharge spending, and support retention activities.

## Project Objectives

- Audit and clean subscriber and recharge datasets.
- Store cleaned data and support analysis using SQLite and SQL.
- Build machine learning models for subscriber churn prediction.
- Segment subscribers based on their behaviour.
- Predict recharge spending and identify revenue at risk.
- Prioritise subscribers for retention.
- Build an AI support copilot using Retrieval-Augmented Generation (RAG).

## Project Structure

```text
Tata-Play-Retention-Copilot/
|
|-- data/
|   |-- data/
|   |   |-- clean/
|   |       |-- plans.csv
|   |       |-- recharges.csv
|   |       |-- subscribers.csv
|   |
|   |-- outputs/
|   |   |-- .gitkeep
|   |
|   |-- tataplay.db
|
|-- outputs/
|   |-- churn_model.joblib
|   |-- rag_eval.csv
|   |-- retention_briefs.jsonl
|   |-- retention_priority.csv
|   |-- segments.csv
|   |-- spend_model.joblib
|   |-- test_scores.csv
|   |-- ticket_classification.csv
|   |-- ticket_extractions.jsonl
|
|-- part_a/
|   |-- __init__.py
|
|-- part_b/
|   |-- __init__.py
|   |-- evaluate_model.py
|   |-- model_features.py
|   |-- train_model.py
|
|-- part_c/
|   |-- __init__.py
|   |-- revenue_prediction.py
|   |-- segmentation.py
|
|-- part_d/
|   |-- __init__.py
|   |-- copilot.py
|   |-- llm_client.py
|   |-- rag_system.py
|   |-- ticket_classifier.py
|   |-- ticket_extraction.py
|
|-- sql/
|   |-- data/
|   |   |-- data.gitkeep
|   |   |-- outputs/
|   |-- queries.sql
|
|-- __init__.py
|-- generate_data.py
|-- mock_llm.py
|-- placeholder
|-- requirements.txt
|-- README.md
```

## Project Modules

### Part A – Data Foundation

- Data auditing and cleaning.
- Duplicate record handling.
- Standardisation of inconsistent values.
- SQLite database creation.
- SQL-based data analysis.

The current `part_a/` folder contains its package initialisation file. The cleaned CSV datasets are currently stored under `data/data/clean/`.

### Part B – Churn Prediction

- Data preprocessing and feature preparation.
- Machine learning pipelines.
- Subscriber churn prediction.
- Model evaluation.
- Churn probability scoring.

Main files: `part_b/model_features.py`, `part_b/train_model.py`, and `part_b/evaluate_model.py`.

### Part C – Customer Segmentation and Revenue Prediction

- Customer segmentation.
- Recharge spending prediction.
- Revenue-at-risk analysis.
- Retention prioritisation.

Main files: `part_c/segmentation.py` and `part_c/revenue_prediction.py`.

### Part D – AI Support Copilot

- Ticket classification.
- Customer information extraction.
- Retrieval-Augmented Generation (RAG).
- Retention briefs.
- Evaluation of AI-generated responses.

Main files: `part_d/copilot.py`, `part_d/llm_client.py`, `part_d/rag_system.py`, `part_d/ticket_classifier.py`, and `part_d/ticket_extraction.py`.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- SQLite
- SQL
- LangChain
- ChromaDB
- Pydantic
- Retrieval-Augmented Generation (RAG)

## Installation

Clone the repository:

```bash
git clone https://github.com/harshaoduri9/Tata-Play-Retention-Copilot.git
cd Tata-Play
