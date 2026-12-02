# AUTO-ML ENGINE & DYNAMIC ETL PIPELINE

A modular Auto-ML engine and dynamic ETL pipeline developed using Python, Pandas, NumPy, Scikit-Learn, and SQLite.

## Project Overview

This project integrates data ingestion, ETL processing, data cleaning, machine learning, model evaluation, and new-data prediction into a unified command-line application.

The system supports:

- Dynamic CSV dataset selection
- SQLite-based data storage
- Data cleaning and validation
- Smart target detection
- Supervised learning
- Unsupervised learning
- Auto-Best clustering
- Reinforcement Learning using Q-Learning
- New-data prediction and cluster assignment

## Project Modules

### 1. Data Manager — `data_manager.py`

Handles:

- Dynamic CSV dataset detection
- Interactive dataset selection
- Pandas data loading
- SQLite database storage
- Dataset information management

### 2. Data Sanitization & Smart Targeting — `data_cleaner.py`

Handles:

- Data retrieval from SQLite
- Data validation and cleaning
- Learning-task validation
- Target identification
- Feature preparation
- X/y separation

### 3. Master AI Router — `master_ai_router.py`

Acts as the central machine-learning controller.

Supports:

**Supervised Learning**
- Linear Regression
- Logistic Regression
- Naive Bayes
- Random Forest
- K-Nearest Neighbors (KNN)

**Unsupervised Learning**
- K-Means
- Hierarchical Clustering
- DBSCAN
- Auto-Best model selection using silhouette score

**Reinforcement Learning**
- Q-Learning

### 4. Prediction Interface — `prediction_interface.py`

Processes new input data using trained models and generates:

- Supervised predictions
- Cluster assignments
- Q-Learning actions

## Project Workflow

CSV Dataset  
↓  
Data Manager  
↓  
SQLite Database  
↓  
Data Sanitization & Smart Targeting  
↓  
Master AI Router  
↓  
Model Training & Evaluation  
↓  
Prediction Interface  
↓  
New Prediction / Decision

## Requirements

- Python 3.x
- Pandas
- NumPy
- Scikit-Learn
- SQLite3

Install the required libraries using:

```bash
pip install -r requirements.txt

## How to Run

Place the required CSV dataset in the same directory as the Python modules.

Then run:

```bash
python master_ai_router.py

Follow the command-line instructions to:

1. Select a dataset
2. Select the learning mode
3. Configure the required options
4. Train and evaluate the model
5. Generate predictions for new data

## Project Structure

```text
AUTO-ML-ENGINE-DYNAMIC-ETL-PIPELINE/
│
├── data_manager.py
├── data_cleaner.py
├── master_ai_router.py
├── prediction_interface.py
├── Titanic.csv
├── requirements.txt
└── README.md

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-Learn
- SQLite
- Machine Learning
- ETL
- Q-Learning

## Author

**Harsh Tiwari**

Roll No.: 16618  
Course: Full Stack Data Science

	
