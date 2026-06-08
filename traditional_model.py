import pickle

# Load model + vectorizer
with open("model/tfidf_vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)

with open("model/logistic_model.pkl", "rb") as f:
    model = pickle.load(f)


def predict_traditional(text):
    X = vectorizer.transform([text])
    probs = model.predict_proba(X)[0]

    fake_prob = probs[0]
    real_prob = probs[1]

    if real_prob > fake_prob:
        return "REAL", real_prob
    else:
        return "FAKE", fake_prob