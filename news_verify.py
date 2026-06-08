import requests
from sentence_transformers import SentenceTransformer, util

API_KEY = "36f14675b60a4236bee753a357d44974"

model = SentenceTransformer(
    'all-MiniLM-L6-v2',
    local_files_only=True
)

# =====================================
# TRUSTED SOURCES
# =====================================
TRUSTED_SOURCES = [
    "Reuters",
    "BBC",
    "NPR",
    "Associated Press",
    "AP",
    "CNN",
    "ABC",
    "CBS",
    "Guardian",
    "Al Jazeera",

    # Indian Sources
    "The Hindu",
    "Hindustan Times",
    "NDTV",
    "NDTV World",
    "Times of India",
    "Indian Express",
    "India Today",
    "Business Standard",
    "News18"
]

# =====================================
# FAKE NEWS INDICATORS
# =====================================
FAKE_KEYWORDS = [
    "fake",
    "false",
    "hoax",
    "misleading",
    "fact check",
    "fact-check",
    "debunked",
    "rumor",
    "rumour",
    "denied",
    "scam",
    "viral claim"
]


def verify_news_online(query):

    url = "https://newsapi.org/v2/everything"

    improved_query = " ".join(
        query.split()[:10]
    )

    params = {
        "q": improved_query,
        "language": "en",
        "sortBy": "relevancy",
        "apiKey": API_KEY,
        "pageSize": 15
    }

    try:

        response = requests.get(
            url,
            params=params,
            timeout=10
        )

        data = response.json()

        articles = data.get(
            "articles",
            []
        )

        verified_articles = []

        fake_indicators = 0

        query_embedding = model.encode(
            improved_query,
            convert_to_tensor=True
        )

        for article in articles:

            title = article.get("title")

            source = article.get(
                "source",
                {}
            ).get("name")

            if not title:
                continue

            title_embedding = model.encode(
                title,
                convert_to_tensor=True
            )

            similarity = util.pytorch_cos_sim(
                query_embedding,
                title_embedding
            ).item()

            if similarity >= 0.45:

                trusted_source = False

                if source:

                    for trusted in TRUSTED_SOURCES:

                        if trusted.lower() in source.lower():
                            trusted_source = True
                            break

                title_lower = title.lower()

                for keyword in FAKE_KEYWORDS:

                    if keyword in title_lower:
                        fake_indicators += 1
                        break

                boosted_score = similarity

                if trusted_source:
                    boosted_score += 0.10

                verified_articles.append({
                    "title": title,
                    "source": source,
                    "url": article.get("url"),
                    "score": round(
                        boosted_score,
                        2
                    ),
                    "trusted": trusted_source
                })

        verified_articles = sorted(
            verified_articles,
            key=lambda x: x["score"],
            reverse=True
        )

        verified_articles = verified_articles[:5]

        # =====================================
        # UNIQUE SOURCES
        # =====================================
        sources = []

        trusted_count = 0

        for article in verified_articles:

            source = article["source"]

            if source and source not in sources:
                sources.append(source)

            if article["trusted"]:
                trusted_count += 1

        # =====================================
        # VERIFICATION SCORE
        # =====================================
        if len(verified_articles) == 0:

            verification_score = 10

        else:

            avg_similarity = (
                sum(
                    article["score"]
                    for article in verified_articles
                )
                /
                len(verified_articles)
            )

            similarity_score = (
                avg_similarity * 100
            )

            article_bonus = min(
                15,
                len(verified_articles) * 3
            )

            trusted_bonus = min(
                20,
                trusted_count * 4
            )

            verification_score = round(
                min(
                    100,
                    similarity_score
                    + article_bonus
                    + trusted_bonus
                )
            )

        return {
            "articles": verified_articles,
            "sources": sources,
            "article_count": len(
                verified_articles
            ),
            "fake_indicators": fake_indicators,
            "verification_score": verification_score
        }

    except Exception as e:

        print(
            "News Verification Error:",
            e
        )

        return {
            "articles": [],
            "sources": [],
            "article_count": 0,
            "fake_indicators": 0,
            "verification_score": 0
        }