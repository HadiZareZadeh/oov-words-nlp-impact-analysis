# Analyzing the Impact of Out-of-Vocabulary Words in NLP Models

## Project Description

This project investigates the impact of Out-of-Vocabulary (OOV) words on NLP model performance. We analyze vocabulary mismatch between training and test sets, and study how different types of OOV words affect model generalization. OOV words are a fundamental challenge in NLP, and understanding their impact is crucial for building robust text classification models.

**Why This Project Matters**:
- **Real-world Challenge**: OOV words are a common problem in production NLP systems
- **Generalization Understanding**: Vocabulary mismatch is a key factor affecting model generalization
- **Model Robustness**: Understanding OOV impact helps build more robust NLP models
- **Preprocessing Strategy**: Informs decisions about vocabulary size, tokenization, and handling unknown words
- **Practical Application**: Directly applicable to real-world NLP deployment scenarios

**Key Research Questions**:
- What is the impact of words appearing in test but not in training?
- How does vocabulary mismatch affect generalization?
- Are rare-word OOVs more harmful than frequent-word OOVs?
- How do different models (classical ML vs. deep learning) handle OOV words?
- What strategies can mitigate the negative impact of OOV words?

## Dataset Description

**Dataset Name**: IMDb Movie Reviews Dataset

**Source**: Stanford AI Lab / TensorFlow Datasets / HuggingFace Datasets

**Dataset Details**:
- **Number of samples**: 50,000 movie reviews
  - Training set: 25,000 reviews
  - Test set: 25,000 reviews
- **Features**: Movie review text (variable length, typically 100-2000 words per review)
- **Target variable**: Sentiment label (binary classification)
  - Positive sentiment: 1
  - Negative sentiment: 0
- **Task**: Binary sentiment classification (predicting positive or negative sentiment)
- **Class distribution**: Balanced (50% positive, 50% negative)
- **Vocabulary**: Natural language with diverse vocabulary, creating real OOV scenarios
- **Text characteristics**: Reviews contain varied writing styles, vocabulary, and lengths

**Why This Dataset**:
- **Text classification**: Binary sentiment classification task is ideal for OOV analysis
- **Real-world vocabulary**: Natural language with diverse vocabulary creates authentic OOV scenarios
- **OOV potential**: Test sets often contain words not seen in training, making it perfect for OOV studies
- **Well-known benchmark**: Standard dataset for NLP research ensures reproducibility and comparability
- **Balanced classes**: Equal distribution prevents class imbalance from confounding OOV analysis
- **Real reviews**: Actual movie reviews provide authentic language patterns and vocabulary usage

**Data Loading**:
```python
# Option 1: TensorFlow Datasets
from tensorflow.keras.datasets import imdb
(X_train, y_train), (X_test, y_test) = imdb.load_data(
    num_words=10000, skip_top=0, maxlen=None
)

# Option 2: HuggingFace Datasets (fallback)
from datasets import load_dataset
dataset = load_dataset("imdb")
```

**IMPORTANT**: No synthetic or hard-coded data is used in this project. All experiments use the real IMDb Movie Reviews dataset loaded from TensorFlow Datasets or HuggingFace. No manually created text strings or repeated example sentences are used.


## Project Structure

```
project9_oov_analysis_nlp/
├── README.md
├── requirements.txt
└── notebooks/
    ├── 01_vocabulary_analysis.ipynb
    ├── 02_oov_experiments.ipynb
    └── 03_model_comparison.ipynb
```

## Key Experiments

### Experiment A: Vocabulary Overlap Analysis
- Compute words in training but not in test
- Compute words in test but not in training
- Measure impact on accuracy
- Analyze OOV word characteristics

### Experiment B: Controlled OOV Injection
- Remove selected words from training vocabulary:
  - Frequent words
  - Rare words
- Observe performance degradation
- Compare TF-IDF + Logistic Regression vs Neural Network

## Learning Objectives

1. Understand vocabulary mismatch in NLP
2. Analyze OOV word impact on model performance
3. Compare classical ML vs deep learning on OOV handling
4. Develop strategies for handling OOV words
5. Explore data-centric NLP insights

## Key Insights

- OOV words significantly impact model performance
- Rare-word OOVs may be more problematic than frequent-word OOVs
- Different models handle OOV differently
- Vocabulary analysis informs preprocessing strategies
