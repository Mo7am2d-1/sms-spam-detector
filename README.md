# SMS Spam Detector

A practice project from my machine learning course, and my first small
NLP project. It classifies SMS messages as spam or ham (legitimate) using
TF-IDF features, and includes a Streamlit web app where you can test your
own messages.

## Dataset

UCI SMS Spam Collection (5,574 messages: 4,827 ham, 747 spam; collected
in 2012). Downloaded from UCI and converted automatically on first run if missing (and included in the offline copy).

## Project structure

- `train.py` - TF-IDF + classifier pipeline, compares Multinomial Naive
  Bayes and Logistic Regression, evaluation, plots.
- `app.py` - Streamlit app: paste a message, get a spam probability.
- `results.svg` - confusion matrix and the words most indicative of spam.
- `sms_spam.csv` - the dataset.

## How to run

```bash
pip install -r requirements.txt
python train.py        # model comparison + plots
streamlit run app.py   # web app on http://localhost:8501
```

## Results (test split = 20%, random_state=42)

| Model               | Accuracy | Spam precision | Spam recall | Spam F1 | 5-fold CV F1 |
|---------------------|----------|----------------|-------------|---------|--------------|
| Logistic Regression | 0.9785   | 1.000          | 0.839       | 0.912   | 0.874        |
| Naive Bayes         | 0.9758   | 0.992          | 0.826       | 0.901   | 0.907        |

![results](results.svg)

## Honest notes

- Practice project. The dataset is from 2012, so modern spam wording may
  score differently.
- Precision is higher than recall on both models: they miss some spam
  (recall ~0.83-0.84) but almost never flag a real message as spam.
