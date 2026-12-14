
# Banking77 – Banking Intent Classification

## Project Overview

This project investigates the application of Machine Learning and Deep Learning in banking informatics.

Using the BANKING77 dataset, two models are developed to classify customer banking queries into 77 different intent categories.

The models compared are:
- Logistic Regression using TF-IDF features.
- A Deep Learning neural network using text vectorisation and word embeddings.

## Dataset

The project uses the BANKING77 dataset, containing 13,083 English banking customer-service queries across 77 intent categories.

The dataset is divided into:
- Training data: 10,003 examples.
- Testing data: 3,080 examples.

Dataset source: https://github.com/PolyAI-LDN/task-specific-datasets/tree/master/banking_data

**Kaggle reproducibility snapshot:**
https://www.kaggle.com/datasets/ahtashamulhaque/banking77-reproducibility-snapshot

## Project Structure

- `data/` – Training and testing datasets.
- `models/` – Saved machine learning and deep learning models.
- `graphs/` – Dataset distribution and model evaluation graphs.
- `explore_data.py` – Initial dataset exploration.
- `preprocess_data.py` – Data preprocessing and Logistic Regression training.
- `train_deep_learning.py` – Deep Learning model training.
- `evaluate_models.py` – Model evaluation and comparison.
- `predict.py` – Predicts intents from new banking questions.
- `requirements.txt` – Required Python libraries.

## Requirements

- Python 3.12
- TensorFlow 2.21.0
- Pandas
- NumPy
- Scikit-learn
- Joblib
- Matplotlib

## Installation

Create and activate a Python virtual environment.

Install the required libraries:

```bash
pip install -r requirements.txt
```

## Running the Project

Run the scripts in the following order:

1. `explore_data.py`
2. `preprocess_data.py`
3. `train_deep_learning.py`
4. `evaluate_models.py`
5. `predict.py`

The training scripts generate the saved model files in the `models/` folder.

The prediction script loads the saved Deep Learning model and label encoder. Enter a banking question when prompted to receive a predicted intent and confidence score.

## Model Performance

Official test set results:

| Metric | Logistic Regression | Deep Learning |
|---|---:|---:|
| Accuracy | 80.84% | 86.14% |
| Precision | 82.38% | 86.75% |
| Recall | 80.84% | 86.14% |
| F1-score | 80.79% | 86.16% |

The Deep Learning model achieved higher performance across all four evaluation metrics. Small variations in the results can occur between training runs because the Deep Learning model uses randomly initialised weights and
stochastic optimisation. This can lead to slightly different model parameters and predictions. However Deep Learning always outperforms Logistic Regression on every run.

## Author

Zilwood Crawley

