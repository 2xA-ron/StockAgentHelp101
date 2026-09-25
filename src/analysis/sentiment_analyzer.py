"""
SentimentAnalyzer

Aggregates sentiment from news, social media, and surveys into a single signal.
"""

from typing import Dict, Any


class SentimentAnalyzer:
    def analyze_text(self, text: str) -> Dict[str, float]:
        """Return polarity and subjectivity for a single text."""
        try:
            from textblob import TextBlob  # type: ignore
            blob = TextBlob(text)
            return {
                "polarity": blob.sentiment.polarity,
                "subjectivity": blob.sentiment.subjectivity,
            }
        except ImportError:
            return {"polarity": 0.0, "subjectivity": 0.0}

    def aggregate_sentiment(self, texts: list) -> Dict[str, Any]:
        """Average sentiment across multiple texts."""
        if not texts:
            return {"average_polarity": 0.0, "average_subjectivity": 0.0, "count": 0}
        polarities = []
        subjectivities = []
        for text in texts:
            result = self.analyze_text(text)
            polarities.append(result["polarity"])
            subjectivities.append(result["subjectivity"])
        return {
            "average_polarity": round(sum(polarities) / len(polarities), 4),
            "average_subjectivity": round(sum(subjectivities) / len(subjectivities), 4),
            "count": len(texts),
        }
