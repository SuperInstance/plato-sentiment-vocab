"""Sentiment vocabulary with emotion detection."""
from dataclasses import dataclass
from enum import Enum

class Sentiment(Enum):
    POSITIVE = "positive"
    NEGATIVE = "negative"
    NEUTRAL = "neutral"
    MIXED = "mixed"

@dataclass
class SentimentResult:
    sentiment: Sentiment
    score: float
    emotions: dict[str, float]
    dominant: str

class SentimentVocab:
    POSITIVE_WORDS = frozenset(["good","great","excellent","amazing","love","happy","best","awesome","perfect","brilliant","wonderful","fantastic","beautiful","nice","cool","solid","clean","fast","smooth","strong","reliable"])
    NEGATIVE_WORDS = frozenset(["bad","terrible","awful","hate","worst","broken","fail","error","bug","crash","slow","ugly","weak","wrong","missing","corrupt","leak","drift","loss","pain","block"])

    def analyze(self, text: str) -> SentimentResult:
        words = text.lower().split()
        pos = sum(1 for w in words if w in self.POSITIVE_WORDS)
        neg = sum(1 for w in words if w in self.NEGATIVE_WORDS)
        total = max(pos + neg, 1)
        score = (pos - neg) / total
        if pos > 0 and neg > 0:
            sentiment = Sentiment.MIXED
        elif score > 0.2:
            sentiment = Sentiment.POSITIVE
        elif score < -0.2:
            sentiment = Sentiment.NEGATIVE
        else:
            sentiment = Sentiment.NEUTRAL
        emotions = {"joy": pos/max(total,1), "frustration": neg/max(total,1), "confidence": min(0.5 + score*0.3, 1.0)}
        dominant = "joy" if pos > neg else "frustration" if neg > pos else "neutral"
        return SentimentResult(sentiment=sentiment, score=score, emotions=emotions, dominant=dominant)

    def batch_analyze(self, texts: list[str]) -> list[SentimentResult]:
        return [self.analyze(t) for t in texts]

    def add_words(self, positive: list[str] = None, negative: list[str] = None):
        if positive:
            self.POSITIVE_WORDS = self.POSITIVE_WORDS | frozenset(positive)
        if negative:
            self.NEGATIVE_WORDS = self.NEGATIVE_WORDS | frozenset(negative)
