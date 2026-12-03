# %%
# =====================================================================
# P9 - Mini Project: Unsupervised & Supervised Topic Modeling
# Dataset : YouTube GTA 6 comments (Indonesian, casual/gaming slang)
# Pipeline: TF-IDF -> NMF (unsupervised topics) -> MultinomialNB
#           (a) predict ground-truth spoiler label
#           (b) predict NMF-derived dominant topic
# Output  : hasil_topic_modeling.csv
# =====================================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import NMF
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix)

RANDOM_STATE = 42  # fixed seed so the split is reproducible in class

# ---------------------------------------------------------------------
# 1. DATA PREPARATION & TF-IDF VECTORIZATION
# ---------------------------------------------------------------------
# The raw dataset uses Indonesian column names, so we map them once to
# the generic names used throughout this notebook:
#   teks_klasik  -> clean_text (preprocessed/cleaned comment text)
#   label_final  -> label      (binary ground-truth: 0 = non-spoiler,
#                                                1 = spoiler)
df = pd.read_csv("komentar_berlabel.csv")
df = df.rename(columns={"teks_klasik": "clean_text", "label_final": "label"})

# Keep ALL rows: fall back to teks_bert/teks when teks_klasik is empty
# (emoji-only/foreign-script comments survive cleaning), then drop the
# single row with no text in any column. Result: 3561 of 3562 rows.
df["clean_text"] = (df["clean_text"]
                    .fillna(df["teks_bert"])
                    .fillna(df["teks"]))
df = df[df["clean_text"].notna() & (df["clean_text"].str.strip() != "")]
df = df.reset_index(drop=True)
df["label"] = df["label"].astype(int)

print("Dataset shape:", df.shape)
print("Label distribution:")
print(df["label"].value_counts())

# TF-IDF settings tuned for SHORT Indonesian comments:
#   max_df=0.90  : drop terms appearing in >90% of comments (too common,
#                  e.g. "bang", "gamenya") - they carry no topic signal
#   min_df=3     : drop terms appearing in fewer than 3 comments -
#                  single-comment typos/slang are pure noise
#   ngram_range  : unigrams + bigrams, so gaming phrases like
#                  "jason lucia" or "story ending" stay together
#   sublinear_tf : log-scaled term frequency tames very long comments
vectorizer = TfidfVectorizer(
    max_df=0.90,
    min_df=3,
    ngram_range=(1, 2),
    sublinear_tf=True,
)
X_tfidf = vectorizer.fit_transform(df["clean_text"])
print("TF-IDF matrix:", X_tfidf.shape,
      f"({X_tfidf.shape[0]} comments x {X_tfidf.shape[1]} terms)")

# ---------------------------------------------------------------------
# 2. UNSUPERVISED TOPIC MODELING WITH NMF
# ---------------------------------------------------------------------
# NMF factorizes TF-IDF (docs x terms) into (docs x topics) and
# (topics x terms). Each topic = a weighted keyword group that we
# interpret manually. init="nndsvda" gives a stable, fast start.
N_TOPICS = 7
nmf = NMF(n_components=N_TOPICS, init="nndsvda", random_state=RANDOM_STATE)
W = nmf.fit_transform(X_tfidf)   # document-topic weights
H = nmf.components_              # topic-term weights

feature_names = vectorizer.get_feature_names_out()

def display_topics(model, feature_names, n_top_words=10):
    """Print the top keywords for every topic so we can name each theme."""
    for topic_idx, topic in enumerate(model.components_):
        top_idx = topic.argsort()[::-1][:n_top_words]
        top_terms = [feature_names[i] for i in top_idx]
        print(f"Topic {topic_idx}: {' | '.join(top_terms)}")

print(f"\n=== NMF Topics (n_components={N_TOPICS}) ===")
display_topics(nmf, feature_names, n_top_words=10)

# Topic names after inspecting the NMF keywords above.
TOPIC_NAMES = {
    0: "Ending Rumors & Plot Twist Speculation",
    1: "Main Storyline & Mission Progression",
    2: "Character Fates, Relationships & Betrayals",
    3: "Gameplay Mechanics, Locations & Easter Eggs",
    4: "Episode Timestamps & Spoiler Warnings",
    5: "Viewer Hype & Creator Commentary",
    6: "Sarcasm, Jokes & Meme Culture",
}

# Dominant topic = the topic with the highest weight for each comment.
df["dominant_topic"] = W.argmax(axis=1)
df["dominant_topic_name"] = df["dominant_topic"].map(TOPIC_NAMES)
print("\nDominant topic distribution:")
print(df["dominant_topic"].value_counts().sort_index())

# ---------------------------------------------------------------------
# 3. SUPERVISED LEARNING WITH MULTINOMIAL NAIVE BAYES
# ---------------------------------------------------------------------
# 3a) Predict the GROUND-TRUTH spoiler label from TF-IDF features.
# Stratified split keeps the rare spoiler class proportioned.
X_train, X_test, y_train, y_test = train_test_split(
    X_tfidf, df["label"], test_size=0.20,
    random_state=RANDOM_STATE, stratify=df["label"])

nb_label = MultinomialNB()
nb_label.fit(X_train, y_train)
y_pred_label = nb_label.predict(X_test)

print("\n=== (a) Naive Bayes vs GROUND-TRUTH labels ===")
print(f"Accuracy : {accuracy_score(y_test, y_pred_label):.4f}")
print(classification_report(y_test, y_pred_label,
                            target_names=["non-spoiler", "spoiler"]))

cm_a = confusion_matrix(y_test, y_pred_label)
plt.figure(figsize=(5, 4))
sns.heatmap(cm_a, annot=True, fmt="d", cmap="Blues", cbar=False,
            xticklabels=["non-spoiler", "spoiler"],
            yticklabels=["non-spoiler", "spoiler"])
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix - NB vs Ground-Truth Label")
plt.tight_layout()
plt.show()

# 3b) Predict the NMF-DERIVED dominant topic from the same TF-IDF
#     features. This shows whether a supervised model can learn and
#     generalize the topic boundaries discovered unsupervised.
T_train, T_test, t_train, t_test = train_test_split(
    X_tfidf, df["dominant_topic"], test_size=0.20,
    random_state=RANDOM_STATE, stratify=df["dominant_topic"])

nb_topic = MultinomialNB()
nb_topic.fit(T_train, t_train)
t_pred = nb_topic.predict(T_test)

print("\n=== (b) Naive Bayes vs NMF dominant topics ===")
print(f"Accuracy : {accuracy_score(t_test, t_pred):.4f}")
topic_labels = [f"Topic {i}\n({TOPIC_NAMES[i]})" for i in range(N_TOPICS)]
print(classification_report(t_test, t_pred))

cm_b = confusion_matrix(t_test, t_pred)
plt.figure(figsize=(6, 5))
sns.heatmap(cm_b, annot=True, fmt="d", cmap="Greens", cbar=False,
            xticklabels=topic_labels, yticklabels=topic_labels)
plt.xlabel("Predicted topic")
plt.ylabel("NMF dominant topic")
plt.title("Confusion Matrix - NB vs NMF Dominant Topic")
plt.tight_layout()
plt.show()

# ---------------------------------------------------------------------
# 4. OUTPUT & EXPORT
# ---------------------------------------------------------------------
# Final table for the report: original text, ground-truth label,
# NMF topic, and the NB prediction made on the ground-truth labels.
df["nb_predicted_label"] = nb_label.predict(X_tfidf)

hasil = df[["clean_text", "label", "dominant_topic",
            "dominant_topic_name", "nb_predicted_label"]].copy()
hasil.to_csv("hasil_topic_modeling.csv", index=False, encoding="utf-8-sig")
print("\nSaved: hasil_topic_modeling.csv", hasil.shape)
