import pytesseract
from PIL import Image
import cv2
import numpy as np
import torch
import torchvision.transforms as transforms
from torchvision import models

from utils.predict import predict_news
from utils.news_verify import verify_news_online

# =====================================
# TESSERACT PATH
# =====================================
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

# =====================================
# LOAD MOBILENET
# =====================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

mobilenet = models.mobilenet_v2(pretrained=True)
mobilenet.eval()
mobilenet.to(device)

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])


# =====================================
# IMAGE AUTHENTICITY DETECTION
# =====================================
def detect_fake_image(image_path):

    try:

        image = cv2.imread(image_path)

        if image is None:
            return "UNKNOWN", 50.0

        gray = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY
        )

        # Blur
        blur = cv2.Laplacian(
            gray,
            cv2.CV_64F
        ).var()

        # Noise
        noise = np.std(gray)

        # Edge Density
        edges = cv2.Canny(
            gray,
            100,
            200
        )

        edge_density = (
            np.sum(edges)
            / edges.size
        )

        heuristic_score = 0

        if blur < 50:
            heuristic_score += 1

        if noise > 60:
            heuristic_score += 1

        if edge_density < 0.01:
            heuristic_score += 1

        # MobileNet Features
        pil_img = Image.fromarray(
            cv2.cvtColor(
                image,
                cv2.COLOR_BGR2RGB
            )
        )

        img_tensor = transform(
            pil_img
        ).unsqueeze(0).to(device)

        with torch.no_grad():

            features = mobilenet.features(
                img_tensor
            )

        feature_variance = torch.var(
            features
        ).item()

        score = heuristic_score

        if feature_variance < 0.5:
            score += 1

        confidence = (
            min(35, blur / 8)
            + min(25, noise / 2)
            + min(20, edge_density * 100)
            + min(15, feature_variance * 10)
        )

        confidence = round(
            max(40, min(95, confidence)),
            2
        )

        if score <= 1:

            return (
                "REAL",
                confidence
            )

        elif score == 2:

            return (
                "SUSPICIOUS",
                confidence
            )

        else:

            return (
                "FAKE",
                confidence
            )

    except Exception as e:

        print(
            "Image Detection Error:",
            e
        )

        return (
            "UNKNOWN",
            50.0
        )


# =====================================
# OCR TEXT EXTRACTION
# =====================================
def extract_text_from_image(image_path):

    try:

        image = cv2.imread(
            image_path
        )

        if image is None:
            return ""

        gray = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY
        )

        gray = cv2.medianBlur(
            gray,
            3
        )

        _, thresh = cv2.threshold(
            gray,
            150,
            255,
            cv2.THRESH_BINARY
        )

        pil_image = Image.fromarray(
            thresh
        )

        text = pytesseract.image_to_string(
            pil_image,
            config='--oem 3 --psm 6'
        )

        return text.strip()

    except Exception as e:

        print(
            "OCR Error:",
            e
        )

        return ""


# =====================================
# NEWS ANALYSIS
# =====================================
def analyze_extracted_text(text):

    if not text or len(text.strip()) < 30:

        return (
            None,
            None,
            "No meaningful text found",
            [],
            0,
            []
        )

    try:

        # -----------------------------
        # BERT Prediction
        # -----------------------------
        label, confidence, keywords, reason = (
            predict_news(text)
        )

        # -----------------------------
        # Online Verification
        # -----------------------------
        verification = verify_news_online(
            text[:250]
        )

        articles = verification.get(
            "articles",
            []
        )

        article_count = verification.get(
            "article_count",
            0
        )

        fake_indicators = verification.get(
            "fake_indicators",
            0
        )

        verification_score = verification.get(
            "verification_score",
            0
        )

        sources = verification.get(
            "sources",
            []
        )

        # =====================================
        # IMPROVED HYBRID DECISION ENGINE
        # =====================================

        # Strong real-world verification
        if (
            verification_score >= 85
            and article_count >= 3
        ):

            final_label = "REAL"

        # Multiple fake indicators online
        elif fake_indicators >= 2:

            final_label = "FAKE"

        # Extremely confident model
        elif confidence >= 92:

            final_label = label

        # Model says REAL and verification supports it
        elif (
            label == "REAL"
            and article_count >= 2
        ):

            final_label = "REAL"

        # Model says FAKE and verification weak
        elif (
            label == "FAKE"
            and verification_score < 50
        ):

            final_label = "FAKE"

        # No supporting evidence
        elif article_count == 0:

            final_label = "SUSPICIOUS"

        # Mixed evidence
        else:

            final_label = "SUSPICIOUS"

        return (
            final_label,
            round(confidence, 2),
            reason,
            articles,
            verification_score,
            sources
        )

    except Exception as e:

        print(
            "Analysis Error:",
            e
        )

        return (
            "SUSPICIOUS",
            50.0,
            "Verification failed",
            [],
            0,
            []
        )