import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# =========================
# LOAD DATA
# =========================
# ⚠️ Change path if needed
df = pd.read_csv("data/cleaned_news.csv")

# Ensure correct columns
df = df[['text', 'label']]

print("Dataset shape:", df.shape)
print(df['label'].value_counts())

# =========================
# SPLIT DATA
# =========================
X = df['text']
y = df['label']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# =========================
# TF-IDF
# =========================
vectorizer = TfidfVectorizer(
    stop_words="english",
    max_features=5000
)

X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# =========================
# MODEL
# =========================
model = LogisticRegression(max_iter=1000)

model.fit(X_train_vec, y_train)

# =========================
# EVALUATION
# =========================
y_pred = model.predict(X_test_vec)

acc = accuracy_score(y_test, y_pred)
print(f"\nAccuracy: {acc * 100:.2f}%")

# =========================
# SAVE FILES
# =========================
with open("model/tfidf_vectorizer.pkl", "wb") as f:
    pickle.dump(vectorizer, f)

with open("model/logistic_model.pkl", "wb") as f:
    pickle.dump(model, f)

print("\n✅ Files saved:")
print("model/tfidf_vectorizer.pkl")
print("model/logistic_model.pkl")