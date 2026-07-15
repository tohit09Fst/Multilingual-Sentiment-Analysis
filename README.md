# Multilingual Sentiment Analysis

This model predicts whether a review is negative, neutral, or positive in multiple languages.

## Usage

```python
from transformers import AutoTokenizer, AutoModelForSequenceClassification

model_id = "TohitPst555/multilingual-sentiment-analysis"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForSequenceClassification.from_pretrained(model_id)
```

## Labels

- 0: Negative
- 1: Neutral
- 2: Positive
