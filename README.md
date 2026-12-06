# Tata Play Subscriber Retention and Support Copilot

## Project Overview

Tata Play Retention Copilot is a data science and machine learning project designed to analyse subscriber behaviour, predict customer churn, identify valuable customer segments, estimate recharge spending, and support customer retention using an AI-powered support copilot.

## Project Objectives

- Audit and clean subscriber and recharge datasets.
- Build machine learning models to predict customer churn.
- Segment subscribers based on their behaviour.
- Predict future recharge spending.
- Identify high-priority customers for retention.
- Build an AI support copilot using Retrieval-Augmented Generation (RAG).

## Project Structure

```text
Tata-Play-Retention-Copilot/
│
├── data/
│   ├── clean/
│   │   ├── subscribers.csv
│   │   ├── recharges.csv
│   │   └── plans.csv
│   └── tataplay.db
│
├── outputs/
│   ├── churn_model.joblib
│   ├── test_scores.csv
│   ├── retention_priority.csv
│   ├── segments.csv
│   ├── spend_model.joblib
│   ├── rag_eval.csv
│   ├── retention_briefs.jsonl
│   ├── ticket_classification.csv
│   └── ticket_extractions.jsonl
│
├── sql/
│   └── queries.sql
│
├── part_a/
│   └── __init__.py
│
├── part_b/
│   ├── __init__.py
│   ├── model_features.py
│   ├── train_model.py
│   └── evaluate_model.py
│
├── part_c/
│   ├── __init__.py
│   ├── segmentation.py
│   └── revenue_prediction.py
│
├── part_d/
│   ├── __init__.py
│   ├── llm_client.py
│   ├── rag_system.py
│   ├── ticket_classifier.py
│   └── ticket_extraction.py
│
├── copilot.py
├── generate_data.py
├── mock_llm.py
├── requirements.txt
└── README.md
```

## Project Modules

### Part A – Data Foundation

- Data auditing and cleaning
- Duplicate record handling
- Standardising inconsistent values
- SQLite database creation
- SQL-based data analysis

### Part B – Churn Prediction

- Data preprocessing
- Machine learning pipelines
- Subscriber churn prediction
- Model evaluation
- Churn probability scoring

### Part C – Customer Segmentation and Revenue Prediction

- Customer segmentation using clustering
- Recharge spending prediction
- Revenue-at-risk analysis
- Retention prioritisation

### Part D – AI Support Copilot

- Ticket classification
- Customer information extraction
- Retrieval-Augmented Generation (RAG)
- Retention briefs
- Evaluation of AI-generated responses

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- SQLite
- Machine Learning
- LangChain
- ChromaDB
- Pydantic
- Retrieval-Augmented Generation (RAG)

## Installation

Clone the repository:

```bash
git clone https://github.com/harshaoduri9/Tata-Play-Retention-Copilot.git
cd Tata-Play-Retention-Copilot
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Project Outputs

The project includes the following outputs:

- Cleaned subscriber, recharge and plan datasets
- SQLite database
- Trained churn prediction model
- Churn prediction test scores
- Customer segmentation results
- Retention priority list
- Recharge spending prediction model
- Ticket classification results
- Ticket extraction results
- RAG evaluation results
- Customer retention briefs

## Author

**Harsha Oduri**

## GitHub Repository

[ Tata Play Retention Copilot ](https://github.com/harshaoduri9/Tata-Play-Retention-Copilot)
