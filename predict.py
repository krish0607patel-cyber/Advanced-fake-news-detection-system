import torch
import re
from transformers import BertTokenizer, BertForSequenceClassification

MODEL_PATH = "model/bert_model"

tokenizer = BertTokenizer.from_pretrained(MODEL_PATH)
model = BertForSequenceClassification.from_pretrained(MODEL_PATH)

model.eval()

TEMPERATURE = 2.5

# =====================================
# HIGH-RISK FAKE NEWS PATTERNS
# =====================================
SUSPICIOUS_PATTERNS = [
    "whatsapp link",
    "forward this",
    "share this",
    "cash transfer",
    "free money",
    "guaranteed",
    "miracle cure",
    "secret cure",
    "government scheme",
    "claim now",
    "registration mandatory",
    "click here",
    "limited time",
    "everyone will receive",
    "every citizen will receive",
    "official whatsapp",
    "viral message"
]


# =====================================
# MAIN PREDICTION
# =====================================
def predict_news(text):

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=256
    )

    with torch.no_grad():
        outputs = model(**inputs)

    logits = outputs.logits

    scaled_logits = logits / TEMPERATURE

    probs = torch.softmax(
        scaled_logits,
        dim=1
    )

    confidence_tensor, predicted_class = torch.max(
        probs,
        dim=1
    )

    label = "REAL" if predicted_class.item() == 1 else "FAKE"

    raw_conf = confidence_tensor.item()

    # =====================================
    # CONFIDENCE CALIBRATION
    # =====================================
    if raw_conf > 0.85:
        raw_conf = 0.85 + (
            (raw_conf - 0.85) * 0.4
        )

    elif raw_conf < 0.60:
        raw_conf = raw_conf * 0.90

    confidence = round(
        raw_conf * 100,
        2
    )

    # =====================================
    # RULE-BASED SAFETY LAYER
    # =====================================
    lower_text = text.lower()

    suspicious_hits = 0

    for pattern in SUSPICIOUS_PATTERNS:

        if pattern in lower_text:
            suspicious_hits += 1

    if suspicious_hits >= 2:

        label = "FAKE"

        confidence = max(
            confidence,
            85.0
        )

    elif suspicious_hits == 1 and confidence < 80:

        label = "SUSPICIOUS"

    # =====================================
    # EXPLAINABILITY
    # =====================================
    keywords = get_important_words(text)

    reason = generate_reason(
        text,
        label,
        keywords,
        suspicious_hits
    )

    return (
        label,
        confidence,
        keywords,
        reason
    )


# =====================================
# KEYWORD EXTRACTION
# =====================================
def get_important_words(text):

    words = re.findall(
        r'\b\w+\b',
        text.lower()
    )

    stopwords = {
        "the","is","and","are","was","were",
        "this","that","with","from","have",
        "has","had","will","would","can",
        "could","should","about","into",
        "over","after","before","under",
        "again","further","then","once"
    }

    words = [
        w for w in words
        if len(w) > 3 and w not in stopwords
    ]

    freq = {}

    for w in words:
        freq[w] = freq.get(w, 0) + 1

    scored = [
        (w, freq[w] + len(w) / 10)
        for w in freq
    ]

    sorted_words = sorted(
        scored,
        key=lambda x: x[1],
        reverse=True
    )

    return [
        w for w, _ in sorted_words[:5]
    ]


# =====================================
# EXPLAINABILITY
# =====================================
def generate_reason(
    text,
    label,
    keywords,
    suspicious_hits
):

    lower_text = text.lower()

    if suspicious_hits >= 2:

        return (
            "The content contains patterns "
            "commonly found in viral misinformation, "
            "scams or unverified social media claims."
        )

    fake_patterns = [
        "secret",
        "shocking",
        "revealed",
        "instant",
        "cure",
        "completely",
        "never",
        "guaranteed",
        "miracle",
        "hidden",
        "unknown"
    ]

    if label == "FAKE":

        for word in fake_patterns:

            if word in lower_text:

                return (
                    "This news contains exaggerated "
                    "or unrealistic claims."
                )

        return (
            "This news lacks sufficient "
            "credible verification."
        )

    elif label == "SUSPICIOUS":

        return (
            "The claim could not be strongly "
            "verified and may require additional "
            "fact checking."
        )

    else:

        return (
            "This news appears consistent with "
            "factual and realistic reporting."
        )


# =====================================
# TEST
# =====================================
if __name__ == "__main__":

    text = input("Enter news text: ")

    label, confidence, keywords, reason = predict_news(text)

    print("\nPrediction:", label)
    print("Confidence:", confidence)
    print("Keywords:", keywords)
    print("Reason:", reason)