# Tata Play Retention Copilot

## Project Overview
Tata Play Retention Copilot is a data science and machine learning project designed to analyse subscriber behaviour, predict customer churn, identify valuable customer segments, and support customer retention using an AI-powered support copilot.

## Project Objectives
- Audit and clean subscriber and recharge data.
- Build machine learning models to predict customer churn.
- Segment subscribers based on their behaviour.
- Predict future recharge spending.
- Identify high-priority customers for retention.
- Build an AI support copilot using retrieval-augmented generation (RAG).

## Project Structure

```text
Tata-Play-Retention-Copilot/
│
├── data/
│   ├── raw/
│   ├── clean/
│   └── tataplay.db
│
├── outputs/
│
├── sql/
│   └── queries.sql
│
├── generate_data.py
├── mock_llm.py
├── copilot.py
├── evaluate_model.py
├── llm_client.py
├── model_features.py
├── rag_system.py
├── revenue_prediction.py
├── segmentation.py
├── ticket_classifier.py
├── ticket_extraction.py
├── train_model.py
├── requirements.txt
└── README.md
```

## Project Modules

### Part A – Data Foundation
- Data auditing and cleaning
- Handling duplicate records and inconsistent values
- SQLite database creation
- SQL-based analysis

### Part B – Churn Prediction
- Data preprocessing
- Machine learning pipelines
- Churn prediction
- Model evaluation

### Part C – Customer Segmentation
- Customer segmentation using clustering
- Recharge spending prediction
- Revenue-at-risk analysis
- Retention prioritisation

### Part D – Support Copilot
- Ticket classification
- Information extraction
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

## Outputs
The project generates data and model outputs, including:
- Cleaned subscriber and recharge datasets
- SQLite database
- Churn prediction model and test scores
- Customer segments
- Retention priority list
- Spending prediction model
- Ticket classification and extraction results
- RAG evaluation results
- Retention briefs

## Author
Harsha Oduri

## Repository
https://github.com/harshaoduri9/Tata-Play-Retention-Copilot
