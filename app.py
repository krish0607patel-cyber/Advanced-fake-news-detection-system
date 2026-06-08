from flask import Flask, render_template, request
from utils.predict import predict_news
from utils.news_verify import verify_news_online
from database import insert_data, get_history

import os
from utils.image_pipeline import (
    detect_fake_image,
    extract_text_from_image,
    analyze_extracted_text
)

app = Flask(__name__)

UPLOAD_FOLDER = "static"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)


# =========================
# HOME ROUTE
# =========================
@app.route('/')
def home():
    return render_template('index.html')


# =========================
# TEXT PREDICTION ROUTE
# =========================
@app.route('/predict', methods=['POST'])
def predict():

    news = request.form['news']

    label, confidence, keywords, reason = predict_news(news)

    # -------------------------
    # News Verification
    # -------------------------
    keyword_query = " ".join(
        keywords[:3]
    )

    verification = verify_news_online(
        keyword_query
    )

    # -------------------------
    # Fallback to full news
    # -------------------------
    if verification.get(
        "article_count",
        0
    ) == 0:

        verification = verify_news_online(
            news[:250]
        )

    articles = verification.get(
        "articles",
        []
    )

    sources = verification.get(
        "sources",
        []
    )

    verification_score = verification.get(
        "verification_score",
        0
    )

    article_count = verification.get(
        "article_count",
        0
    )

    fake_indicators = verification.get(
        "fake_indicators",
        0
    )

    # =====================================
    # HYBRID DECISION ENGINE
    # =====================================
    if (
        verification_score >= 85
        and article_count >= 3
        and fake_indicators == 0
    ):

        label = "REAL"

        reason = (
            "Multiple trusted news sources "
            "support this claim."
        )

    elif fake_indicators >= 2:

        label = "FAKE"

    elif (
        label == "FAKE"
        and verification_score >= 60
    ):

        label = "SUSPICIOUS"

        reason = (
            "The AI model flagged concerns, "
            "but trusted sources report "
            "similar information."
        )

    # -------------------------
    # Source Diversity
    # -------------------------
    source_diversity = min(
        100,
        len(sources) * 20
    )

    # -------------------------
    # Trust Score
    # -------------------------
    trust_score = round(
        (confidence * 0.50)
        +
        (verification_score * 0.35)
        +
        (source_diversity * 0.15)
    )

    # -------------------------
    # Fake News Penalty
    # -------------------------
    if label == "FAKE":

        trust_score = max(
            10,
            trust_score - 30
        )

    # -------------------------
    # Trust Level
    # -------------------------
    if trust_score >= 90:

        trust_level = "High"

    elif trust_score >= 70:

        trust_level = "Medium"

    else:

        trust_level = "Low"

    # -------------------------
    # Save History
    # -------------------------
    insert_data(
        news,
        label,
        confidence
    )

    return render_template(
        'result.html',
        prediction=label,
        confidence=confidence,
        trust_score=trust_score,
        trust_level=trust_level,
        verification_score=verification_score,
        sources=sources,
        news=news,
        keywords=keywords,
        reason=reason,
        articles=articles
    )


# =========================
# IMAGE PREDICTION ROUTE
# =========================
@app.route('/predict_image', methods=['POST'])
def predict_image():

    if 'image' not in request.files:
        return "No file uploaded"

    file = request.files['image']

    if file.filename == '':
        return "No selected file"

    filename = file.filename.replace(
        " ",
        "_"
    )

    filepath = os.path.join(
        UPLOAD_FOLDER,
        filename
    )

    file.save(filepath)

    # -------------------------
    # Image Authenticity
    # -------------------------
    img_label, img_conf = detect_fake_image(
        filepath
    )

    # -------------------------
    # OCR Extraction
    # -------------------------
    extracted_text = extract_text_from_image(
        filepath
    )

    # -------------------------
    # News Analysis
    # -------------------------
    if extracted_text and len(
        extracted_text.strip()
    ) > 5:

        (
            final_label,
            final_conf,
            reason,
            articles,
            verification_score,
            sources
        ) = analyze_extracted_text(
            extracted_text
        )

        source_diversity = min(
            100,
            len(sources) * 20
        )

        trust_score = round(
            (final_conf * 0.35)
            +
            (verification_score * 0.25)
            +
            (img_conf * 0.25)
            +
            (source_diversity * 0.15)
        )

        # -------------------------
        # Fake News Penalty
        # -------------------------
        if final_label == "FAKE":

            trust_score = max(
                10,
                trust_score - 30
            )

        # -------------------------
        # Trust Level
        # -------------------------
        if trust_score >= 90:

            trust_level = "High"

        elif trust_score >= 70:

            trust_level = "Medium"

        else:

            trust_level = "Low"

    else:

        final_label = None
        final_conf = None

        reason = (
            "No meaningful text found in image"
        )

        articles = []
        sources = []

        verification_score = 0
        trust_score = 0
        trust_level = "Low"

    return render_template(
        "image_result.html",
        image_path=filepath,
        img_label=img_label,
        img_conf=img_conf,
        extracted_text=extracted_text,
        prediction=final_label,
        confidence=final_conf,
        reason=reason,
        articles=articles,
        sources=sources,
        verification_score=verification_score,
        trust_score=trust_score,
        trust_level=trust_level
    )


# =========================
# HISTORY PAGE
# =========================
@app.route('/history')
def history_page():

    history = get_history()

    return render_template(
        'history.html',
        history=history
    )


# =========================
# RUN APP
# =========================
if __name__ == "__main__":
    app.run(debug=True)