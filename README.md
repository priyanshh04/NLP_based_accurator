# NLP-Based Banking Complaint Classification

An intelligent banking complaint classification system that uses Natural Language Processing (NLP) and Transformer-based models to categorize customer complaints, analyze sentiment, and evaluate classification accuracy against a traditional rule-based approach.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/priyanshh04/NLP_based_accurator/blob/main/NLP_based_accurator.ipynb)

## Overview

Traditional rule-based classification systems rely on predefined keywords, making them less effective when customers express similar problems using different terminology.

This project explores how pretrained language models can improve complaint classification by understanding contextual meaning and semantic relationships.

## Features

- Rule-based complaint classification
- NLP-based zero-shot classification
- Customer sentiment analysis
- Classification accuracy comparison
- Model confidence scores
- Confusion matrix visualization
- Interactive complaint input
- Structured JSON output
- Automatic CPU and GPU selection

## Tech Stack

| Technology | Purpose |
|------------|---------|
| Python | Programming language |
| Hugging Face Transformers | Pretrained NLP models |
| PyTorch | Deep learning framework |
| Pandas | Data manipulation |
| Scikit-learn | Model evaluation |
| Matplotlib | Data visualization |
| Google Colab | Development and execution |

## Models Used

### 1. BART Large MNLI

**Model:** `facebook/bart-large-mnli`

Used for zero-shot text classification to categorize banking complaints without requiring task-specific model training.

### 2. DistilBERT

**Model:** `distilbert-base-uncased-finetuned-sst-2-english`

Used for sentiment analysis to identify positive and negative sentiments in customer complaints.

## Complaint Categories

- Fund Transfer
- Login Issue
- Card Issue
- Fraud

The rule-based classifier also returns `Other` when no predefined keyword matches.

## System Workflow

```mermaid
flowchart TD
    A[Customer Complaint] --> B[Rule-Based Classification]
    A --> C[NLP-Based Classification]
    A --> D[Sentiment Analysis]
    B --> E[Performance Evaluation]
    C --> E
    E --> F[Accuracy and Confusion Matrix]
    C --> G[Structured JSON Output]
    D --> G
```

## Performance Comparison

The following results were obtained using the eight sample complaints included in the notebook.

| Classification Method | Correct Predictions | Accuracy |
|----------------------|---------------------|----------|
| Rule-Based Classifier | 3/8 | 37.50% |
| NLP-Based Classifier | 6/8 | 75.00% |

**Accuracy improvement: 37.50 percentage points**

The NLP-based approach achieved twice the accuracy of the rule-based classifier on the sample dataset.

These results are intended for demonstration purposes. A larger and more diverse dataset is required to evaluate real-world performance.

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/priyanshh04/NLP_based_accurator.git
cd NLP_based_accurator
```

### 2. Install dependencies

```bash
pip install transformers torch pandas scikit-learn matplotlib notebook
```

### 3. Launch Jupyter Notebook

```bash
jupyter notebook
```

Open `NLP_based_accurator.ipynb` and execute the cells sequentially.

Alternatively, use the Google Colab link provided above.

An internet connection is required for the initial model downloads.

## Example Usage

### Input

```text
I sent money but the receiver did not get it.
```

### Sample Output

```json
{
    "complaint": "I sent money but the receiver did not get it.",
    "category": "Fund Transfer",
    "model_score": 0.6156,
    "sentiment": "NEGATIVE"
}
```

Actual model scores may vary depending on the input and execution environment.

## Project Structure

```text
NLP_based_accurator/
├── NLP_based_accurator.ipynb
└── README.md
```

## Key Concepts Implemented

- Natural Language Processing (NLP)
- Zero-Shot Classification
- Transformer Architecture
- Natural Language Inference (NLI)
- Sentiment Analysis
- Pretrained Language Models
- Rule-Based Classification
- Model Evaluation
- Confusion Matrix
- Data Visualization

## Future Enhancements

- Integration with larger banking complaint datasets
- Multilingual complaint classification
- Fine-tuning domain-specific language models
- REST API integration using FastAPI
- Real-time complaint processing
- Automated complaint prioritization
- Database integration
- Interactive analytics dashboard

## Author

**Priyansh Gangwar**

- [GitHub](https://github.com/priyanshh04)
- [LinkedIn](https://www.linkedin.com/in/priyansh-gangwar-955793307/)
