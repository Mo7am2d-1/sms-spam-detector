"""SMS spam detection: full training pipeline (basic NLP).

Dataset: UCI SMS Spam Collection (5574 text messages, ham or spam).
Pipeline: TF-IDF features + classifier. Compares Multinomial Naive Bayes
and Logistic Regression on a held-out test split and 5-fold CV.
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, ConfusionMatrixDisplay)

# 1. Load
import os, csv, zipfile, urllib.request
if not os.path.exists("sms_spam.csv"):
    print("sms_spam.csv not found, downloading from UCI ...")
    urllib.request.urlretrieve(
        "https://archive.ics.uci.edu/ml/machine-learning-databases/00228/smsspamcollection.zip",
        "spam.zip")
    with zipfile.ZipFile("spam.zip") as z:
        lines = z.read("SMSSpamCollection").decode("utf-8").strip().split("\n")
    rows = [l.split("\t", 1) for l in lines]
    rows = [r for r in rows if len(r) == 2]
    with open("sms_spam.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["label", "message"])
        w.writerows(rows)
    os.remove("spam.zip")

df = pd.read_csv("sms_spam.csv")
print(f"Loaded {len(df)} messages: {dict(df['label'].value_counts())}")
print(f"Spam rate: {(df['label'] == 'spam').mean():.1%}\n")

X_train, X_test, y_train, y_test = train_test_split(
    df["message"], df["label"], test_size=0.2, random_state=42, stratify=df["label"])
cv = StratifiedKFold(5, shuffle=True, random_state=42)

# 2. TF-IDF + classifier, two models
models = {
    "Naive Bayes": MultinomialNB(),
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
}

results = {}
fitted = {}
for name, clf in models.items():
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(stop_words="english", min_df=2)),
        ("model", clf),
    ])
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)
    y_bin = (df["label"] == "spam").astype(int)
    cv_f1 = cross_val_score(pipe, df["message"], y_bin, cv=cv, scoring="f1").mean()
    results[name] = {
        "accuracy": accuracy_score(y_test, pred),
        "precision": precision_score(y_test, pred, pos_label="spam"),
        "recall": recall_score(y_test, pred, pos_label="spam"),
        "f1": f1_score(y_test, pred, pos_label="spam"),
        "cv_f1": cv_f1,
    }
    fitted[name] = pipe
    r = results[name]
    print(f"{name:20s} acc={r['accuracy']:.4f} prec={r['precision']:.3f} "
          f"rec={r['recall']:.3f} f1={r['f1']:.3f} cv_f1={cv_f1:.3f}")

best = max(results, key=lambda k: results[k]["f1"])
print(f"\nBest model by spam F1: {best}")

# 3. Plots: confusion matrix + top spam words (logistic coefficients or NB log-prob)
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
cm = confusion_matrix(y_test, fitted[best].predict(X_test), labels=["ham", "spam"])
ConfusionMatrixDisplay(cm, display_labels=["ham", "spam"]).plot(ax=axes[0], cmap="Blues", colorbar=False)
axes[0].set_title(f"{best} - confusion matrix")

pipe = fitted[best]
vocab = np.array(pipe.named_steps["tfidf"].get_feature_names_out())
model = pipe.named_steps["model"]
if hasattr(model, "coef_"):
    weights = model.coef_[0]
else:
    weights = model.feature_log_prob_[1] - model.feature_log_prob_[0]
top = vocab[np.argsort(weights)[-15:]]
top_w = np.sort(weights)[-15:]
axes[1].barh(top, top_w)
axes[1].set_title("Words most indicative of spam")
plt.tight_layout()
plt.savefig("results.svg")
print("Saved results.svg")
