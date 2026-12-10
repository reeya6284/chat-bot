"""NLP text preprocessing and cosine-similarity FAQ matching engine."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

NLTK_PACKAGES = ("punkt", "punkt_tab", "stopwords", "wordnet", "omw-1.4")

CONTRACTIONS = {
    "can't": "cannot",
    "won't": "will not",
    "don't": "do not",
    "doesn't": "does not",
    "didn't": "did not",
    "isn't": "is not",
    "aren't": "are not",
    "wasn't": "was not",
    "weren't": "were not",
    "haven't": "have not",
    "hasn't": "has not",
    "i'm": "i am",
    "you're": "you are",
    "it's": "it is",
    "that's": "that is",
    "what's": "what is",
    "how's": "how is",
    "where's": "where is",
}

INTENT_RESPONSES = {
    "greeting": (
        {"hi", "hello", "hey", "greetings", "morning", "afternoon", "evening"},
        "Hello! I'm the NovaCloud FAQ Assistant. Ask me anything about accounts, billing, file syncing, sharing, security, or our API.",
    ),
    "gratitude": (
        {"thanks", "thank", "thx", "appreciate"},
        "You're welcome! Let me know if you have any other questions about NovaCloud.",
    ),
    "farewell": (
        {"bye", "goodbye", "see", "later", "exit", "quit"},
        "Goodbye! Feel free to come back anytime if you need help with NovaCloud.",
    ),
}


LOCAL_NLTK_DIR = Path(__file__).resolve().parent.parent / "nltk_data"


def ensure_nltk_data() -> None:
    """Register local nltk_data and download missing corpora if needed."""
    local_dir_str = str(LOCAL_NLTK_DIR)
    if LOCAL_NLTK_DIR.exists() and local_dir_str not in nltk.data.path:
        nltk.data.path.insert(0, local_dir_str)

    resource_paths = {
        "punkt": ("tokenizers/punkt",),
        "punkt_tab": ("tokenizers/punkt_tab",),
        "stopwords": ("corpora/stopwords", "corpora/stopwords.zip"),
        "wordnet": ("corpora/wordnet", "corpora/wordnet.zip"),
        "omw-1.4": ("corpora/omw-1.4", "corpora/omw-1.4.zip"),
    }
    for pkg, candidates in resource_paths.items():
        if any(_resource_exists(path) for path in candidates):
            continue
        nltk.download(pkg, download_dir=local_dir_str, quiet=True)


def _resource_exists(resource_path: str) -> bool:
    try:
        nltk.data.find(resource_path)
        return True
    except LookupError:
        return False


@dataclass(frozen=True)
class FAQItem:
    """Represents a single FAQ entry from the knowledge base."""

    id: str
    category: str
    question: str
    answer: str
    keywords: tuple[str, ...] = ()


@dataclass(frozen=True)
class MatchResult:
    """Result returned by the FAQ chatbot for a user query."""

    answered: bool
    reply: str
    confidence: float
    matched_faq: FAQItem | None
    suggestions: list[FAQItem]
    processed_tokens: list[str]


class TextPreprocessor:
    """Preprocesses raw text using NLTK tokenization, cleaning, and lemmatization."""

    def __init__(self, extra_stopwords: Iterable[str] = ()) -> None:
        ensure_nltk_data()
        self._lemmatizer = WordNetLemmatizer()
        # Keep negation/direction words while filtering generic question & filler stopwords
        default_stops = set(stopwords.words("english"))
        keep_words = {"not", "no", "off", "up", "down"}
        self._stop_words = (default_stops - keep_words) | set(extra_stopwords)

    def normalize_contractions(self, text: str) -> str:
        """Expand common English contractions before tokenization."""
        lowered = text.lower()
        for contraction, expanded in CONTRACTIONS.items():
            lowered = re.sub(rf"\b{re.escape(contraction)}\b", expanded, lowered)
        return lowered

    def preprocess(self, text: str) -> list[str]:
        """Clean, tokenize, remove stopwords, and lemmatize input text."""
        cleaned = self.normalize_contractions(text)
        # Keep alphanumeric tokens (preserving 2fa, soc2, aes256, etc.)
        cleaned = re.sub(r"[^a-z0-9\s]", " ", cleaned)
        tokens = word_tokenize(cleaned)

        processed: list[str] = []
        for token in tokens:
            if token in self._stop_words or len(token) < 2:
                continue
            lemma = self._lemmatizer.lemmatize(token, pos="v")
            lemma = self._lemmatizer.lemmatize(lemma, pos="n")
            if lemma not in self._stop_words:
                processed.append(lemma)
        return processed

    def preprocess_to_str(self, text: str) -> str:
        """Return space-joined preprocessed tokens for vectorization."""
        return " ".join(self.preprocess(text))


class FAQChatbot:
    """Matches user queries against an FAQ dataset using TF-IDF cosine similarity."""

    def __init__(
        self,
        faq_path: str | Path,
        similarity_threshold: float = 0.16,
        top_k_suggestions: int = 3,
    ) -> None:
        self.faq_path = Path(faq_path)
        self.similarity_threshold = similarity_threshold
        self.top_k_suggestions = top_k_suggestions
        self.preprocessor = TextPreprocessor()

        self.product_name, self.faqs = self._load_faqs(self.faq_path)
        self._vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            sublinear_tf=True,
        )
        self._faq_matrix = self._build_index()

    @staticmethod
    def _load_faqs(path: Path) -> tuple[str, list[FAQItem]]:
        with path.open("r", encoding="utf-8") as f:
            payload = json.load(f)

        product = payload.get("product", "FAQ Assistant")
        items = [
            FAQItem(
                id=entry["id"],
                category=entry["category"],
                question=entry["question"],
                answer=entry["answer"],
                keywords=tuple(entry.get("keywords", [])),
            )
            for entry in payload["faqs"]
        ]
        return product, items

    def _build_index(self):
        # Combine question (weighted twice) and keywords so canonical questions rank highest
        corpus = []
        for item in self.faqs:
            q_clean = self.preprocessor.preprocess_to_str(item.question)
            kw_clean = self.preprocessor.preprocess_to_str(" ".join(item.keywords))
            cat_clean = self.preprocessor.preprocess_to_str(item.category)
            corpus.append(f"{q_clean} {q_clean} {kw_clean} {cat_clean}".strip())
        return self._vectorizer.fit_transform(corpus)

    def _check_small_talk(self, query: str) -> str | None:
        raw_words = re.findall(r"[a-z]+", query.lower())
        if not raw_words or len(raw_words) > 4:
            return None
        word_set = set(raw_words)
        for _intent, (triggers, reply) in INTENT_RESPONSES.items():
            if word_set & triggers:
                return reply
        return None

    def get_categories(self) -> dict[str, list[FAQItem]]:
        """Group all FAQs by category."""
        grouped: dict[str, list[FAQItem]] = {}
        for faq in self.faqs:
            grouped.setdefault(faq.category, []).append(faq)
        return grouped

    def answer(self, query: str) -> MatchResult:
        """Find the best matching FAQ answer for the given user question."""
        stripped = query.strip()
        if not stripped:
            return MatchResult(
                answered=False,
                reply="Please type a question so I can help you.",
                confidence=0.0,
                matched_faq=None,
                suggestions=self.faqs[: self.top_k_suggestions],
                processed_tokens=[],
            )

        small_talk_reply = self._check_small_talk(stripped)
        if small_talk_reply is not None:
            return MatchResult(
                answered=True,
                reply=small_talk_reply,
                confidence=1.0,
                matched_faq=None,
                suggestions=[],
                processed_tokens=[],
            )

        tokens = self.preprocessor.preprocess(stripped)
        processed_query = " ".join(tokens)
        if not processed_query:
            return MatchResult(
                answered=False,
                reply="I couldn't extract meaningful keywords from that. Try asking about accounts, billing, storage, sharing, or security.",
                confidence=0.0,
                matched_faq=None,
                suggestions=self.faqs[: self.top_k_suggestions],
                processed_tokens=tokens,
            )

        query_vec = self._vectorizer.transform([processed_query])
        scores = cosine_similarity(query_vec, self._faq_matrix).flatten()
        ranked_indices = scores.argsort()[::-1]

        best_idx = int(ranked_indices[0])
        best_score = float(scores[best_idx])
        best_faq = self.faqs[best_idx]

        other_indices = [int(i) for i in ranked_indices[1 : 1 + self.top_k_suggestions] if scores[i] > 0.05]
        suggestions = [self.faqs[i] for i in other_indices]

        if best_score < self.similarity_threshold:
            fallback_suggestions = [self.faqs[int(i)] for i in ranked_indices[: self.top_k_suggestions]]
            return MatchResult(
                answered=False,
                reply=(
                    "I'm not completely sure I found an exact answer to that question. "
                    "You can try rephrasing, or check one of the suggested questions below."
                ),
                confidence=round(best_score, 4),
                matched_faq=None,
                suggestions=fallback_suggestions,
                processed_tokens=tokens,
            )

        return MatchResult(
            answered=True,
            reply=best_faq.answer,
            confidence=round(best_score, 4),
            matched_faq=best_faq,
            suggestions=suggestions,
            processed_tokens=tokens,
        )
