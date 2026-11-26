"""Streamlit app: SMS spam detector.

Trains a TF-IDF + logistic regression pipeline on the UCI SMS Spam
Collection (included as sms_spam.csv) and classifies a message you type.

Run with:  streamlit run app.py
"""

import pandas as pd
import streamlit as st
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


@st.cache_resource
def train_model():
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
    X_tr, X_te, y_tr, y_te = train_test_split(
        df["message"], df["label"], test_size=0.2, random_state=42, stratify=df["label"])
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(stop_words="english", min_df=2)),
        ("model", LogisticRegression(max_iter=1000, random_state=42)),
    ])
    pipe.fit(X_tr, y_tr)
    pred = pipe.predict(X_te)
    stats = {"accuracy": accuracy_score(y_te, pred),
             "precision": precision_score(y_te, pred, pos_label="spam"),
             "recall": recall_score(y_te, pred, pos_label="spam"),
             "f1": f1_score(y_te, pred, pos_label="spam")}
    return pipe, df, stats


pipe, df, stats = train_model()

st.title("SMS spam detector")
st.write("Practice project on the UCI SMS Spam Collection "
         f"({len(df)} messages, {(df['label'] == 'spam').mean():.0%} spam).")
st.write(f"Test split - accuracy **{stats['accuracy']:.3f}**, spam precision "
         f"**{stats['precision']:.3f}**, spam recall **{stats['recall']:.3f}**, "
         f"F1 **{stats['f1']:.3f}**")

msg = st.text_area("Type or paste an SMS message:", height=100,
                   placeholder="WINNER!! You have won a $1000 prize, call now...")
if msg.strip():
    proba = pipe.predict_proba([msg])[0]
    p_spam = proba[list(pipe.classes_).index("spam")]
    if p_spam >= 0.5:
        st.error(f"SPAM (probability {p_spam:.1%})")
    else:
        st.success(f"Looks like ham (spam probability {p_spam:.1%})")
st.caption("Educational model trained on SMS messages collected in 2012 - "
           "modern spam wording may score differently.")
