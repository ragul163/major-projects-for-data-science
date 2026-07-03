
import re
import numpy as np
import pandas as pd

import nltk
nltk.download("stopwords")
nltk.download("wordnet")
nltk.download("punkt")
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, accuracy_score, roc_auc_score


# 1. Load Data

df = pd.read_csv("IMDB Dataset.csv")   # columns: review, sentiment
df["label"] = df["sentiment"].map({"positive": 1, "negative": 0})

print(df.shape)
print(df["label"].value_counts())


# 2. Text Preprocessing

stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

def clean_text(text):
    text = re.sub(r"<.*?>", " ", text)              # remove HTML tags
    text = re.sub(r"[^a-zA-Z\s]", " ", text)         # remove punctuation/numbers
    text = text.lower()
    tokens = word_tokenize(text)
    tokens = [lemmatizer.lemmatize(w) for w in tokens if w not in stop_words and len(w) > 2]
    return " ".join(tokens)

print("\nCleaning text (this takes a few minutes on 50k reviews)...")
df["clean_review"] = df["review"].apply(clean_text)

X_train, X_test, y_train, y_test = train_test_split(
    df["clean_review"], df["label"], test_size=0.2, stratify=df["label"], random_state=42
)


# 3. MODEL 1: Naive Bayes + TF-IDF

tfidf = TfidfVectorizer(max_features=10000, ngram_range=(1, 2))
X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

nb_param_grid = {"alpha": [0.1, 0.5, 1.0, 2.0]}
nb_search = GridSearchCV(MultinomialNB(), nb_param_grid, scoring="accuracy", cv=5)
nb_search.fit(X_train_tfidf, y_train)

nb_best = nb_search.best_estimator_
nb_preds = nb_best.predict(X_test_tfidf)
nb_proba = nb_best.predict_proba(X_test_tfidf)[:, 1]

print(f"\n--- Naive Bayes + TF-IDF (best alpha={nb_search.best_params_['alpha']}) ---")
print(classification_report(y_test, nb_preds, digits=4))
print(f"ROC-AUC: {roc_auc_score(y_test, nb_proba):.4f}")


# 4. MODEL 2: LSTM + Word2Vec-style learned embeddings

from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout, Bidirectional
from tensorflow.keras.callbacks import EarlyStopping

MAX_VOCAB = 15000
MAX_LEN = 200

tokenizer = Tokenizer(num_words=MAX_VOCAB, oov_token="<OOV>")
tokenizer.fit_on_texts(X_train)

X_train_seq = pad_sequences(tokenizer.texts_to_sequences(X_train), maxlen=MAX_LEN, padding="post")
X_test_seq = pad_sequences(tokenizer.texts_to_sequences(X_test), maxlen=MAX_LEN, padding="post")

lstm_model = Sequential([
    Embedding(input_dim=MAX_VOCAB, output_dim=128, input_length=MAX_LEN),
    Bidirectional(LSTM(64, return_sequences=False)),
    Dropout(0.4),
    Dense(32, activation="relu"),
    Dropout(0.3),
    Dense(1, activation="sigmoid")
])

lstm_model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
lstm_model.summary()

early_stop = EarlyStopping(monitor="val_loss", patience=2, restore_best_weights=True)

history = lstm_model.fit(
    X_train_seq, y_train,
    validation_split=0.1,
    epochs=10,
    batch_size=64,
    callbacks=[early_stop]
)

lstm_proba = lstm_model.predict(X_test_seq).flatten()
lstm_preds = (lstm_proba > 0.5).astype(int)

print("\n--- LSTM + Embeddings ---")
print(classification_report(y_test, lstm_preds, digits=4))
print(f"ROC-AUC: {roc_auc_score(y_test, lstm_proba):.4f}")


# 5. MODEL 3: BERT (fine-tuned transformer, HuggingFace)
#    Note: use a SUBSET for training if no GPU - BERT is heav

from transformers import BertTokenizer, TFBertForSequenceClassification
import tensorflow as tf

BERT_MODEL = "bert-base-uncased"
bert_tokenizer = BertTokenizer.from_pretrained(BERT_MODEL)

# Use raw (uncleaned) text for BERT - it handles its own tokenization
train_texts = df["review"].iloc[X_train.index].tolist()
test_texts = df["review"].iloc[X_test.index].tolist()

def bert_encode(texts, max_len=256):
    return bert_tokenizer(
        texts, max_length=max_len, truncation=True,
        padding="max_length", return_tensors="tf"
    )

train_encodings = bert_encode(train_texts)
test_encodings = bert_encode(test_texts)

train_dataset = tf.data.Dataset.from_tensor_slices((
    dict(train_encodings), y_train.values
)).shuffle(1000).batch(16)

test_dataset = tf.data.Dataset.from_tensor_slices((
    dict(test_encodings), y_test.values
)).batch(16)

bert_model = TFBertForSequenceClassification.from_pretrained(BERT_MODEL, num_labels=2)

optimizer = tf.keras.optimizers.Adam(learning_rate=2e-5)
bert_model.compile(optimizer=optimizer,
                    loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
                    metrics=["accuracy"])

# NOTE: Full fine-tuning is slow on CPU. Use Colab GPU/TPU runtime for this step.
bert_model.fit(train_dataset, validation_data=test_dataset, epochs=2)

bert_preds_logits = bert_model.predict(test_dataset).logits
bert_preds = np.argmax(bert_preds_logits, axis=1)

print("\n--- BERT (fine-tuned) ---")
print(classification_report(y_test, bert_preds, digits=4))


# 6. Final Comparison Summary

print("\n=== Model Comparison ===")
print(f"Naive Bayes + TF-IDF : Accuracy={accuracy_score(y_test, nb_preds):.4f}")
print(f"LSTM + Embeddings    : Accuracy={accuracy_score(y_test, lstm_preds):.4f}")
print(f"BERT (fine-tuned)    : Accuracy={accuracy_score(y_test, bert_preds):.4f}")