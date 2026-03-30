"""
scorer_v2.py — Improved multi-objective scorer with better signal and variance.

Changes from v1:
  - differentiation: intro-only embedding (first 400 chars) + unique vocab ratio,
    uses average competitor similarity instead of max (more variance)
  - human_score: real linguistic signals — sentence burstiness, contraction density,
    pronoun ratio, lexical diversity — not surface keyword matching
  - keyword_proximity: blends embedding cosine sim with literal keyword term frequency
"""

import re
import math
import numpy as np
from embedder import embed, cosine_similarity
from collections import Counter


# ── Human score ────────────────────────────────────────────────────────────────

def _sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r'[.!?]+', text) if len(s.strip().split()) > 3]


def _burstiness(text: str) -> float:
    """
    Burstiness of sentence lengths: high variance = human, low variance = AI.
    Returns 0-100 where 100 = maximally bursty (human-like).
    """
    sents = _sentences(text)
    if len(sents) < 4:
        return 50.0
    lengths = [len(s.split()) for s in sents]
    mean = sum(lengths) / len(lengths)
    variance = sum((l - mean) ** 2 for l in lengths) / len(lengths)
    std = math.sqrt(variance)
    # CV (coefficient of variation) — high = bursty
    cv = std / mean if mean > 0 else 0
    # Human writing typically CV > 0.5, AI often < 0.4
    score = min(100.0, cv * 150)
    return score


def _contraction_density(text: str) -> float:
    """Contractions signal casual human voice. Returns 0-100."""
    contractions = re.findall(
        r"\b(don't|doesn't|can't|won't|isn't|aren't|it's|that's|there's|they're|"
        r"we're|you're|I'm|I've|I'll|I'd|we've|they've|couldn't|wouldn't|shouldn't|"
        r"haven't|hasn't|hadn't|didn't|wasn't|weren't)\b",
        text, re.IGNORECASE
    )
    words = text.split()
    if not words:
        return 0.0
    density = len(contractions) / len(words)
    # Typical human blog: 1-4% contractions
    return min(100.0, density * 3000)


def _pronoun_ratio(text: str) -> float:
    """First/second person pronouns = engaged human voice. Returns 0-100."""
    pronouns = re.findall(
        r'\b(I|you|we|our|your|my|me|us)\b', text, re.IGNORECASE
    )
    words = text.split()
    if not words:
        return 0.0
    ratio = len(pronouns) / len(words)
    return min(100.0, ratio * 2000)


def _lexical_diversity(text: str) -> float:
    """Type-token ratio on content words. Higher = more diverse vocabulary = human."""
    words = re.findall(r'\b[a-z]{4,}\b', text.lower())
    if len(words) < 10:
        return 50.0
    # Use moving window TTR for length-independence
    window = min(50, len(words))
    ttrs = []
    for i in range(0, len(words) - window, window // 2):
        chunk = words[i:i+window]
        ttrs.append(len(set(chunk)) / len(chunk))
    ttr = sum(ttrs) / len(ttrs) if ttrs else len(set(words)) / len(words)
    return min(100.0, ttr * 120)


def _short_sentence_ratio(text: str) -> float:
    """
    Short punchy sentences (< 8 words) are a human writing tell.
    AI tends to write full, complete, well-structured sentences.
    Returns 0-100 based on % of sentences that are short.
    """
    sents = _sentences(text)
    if not sents:
        return 0.0
    short = sum(1 for s in sents if len(s.split()) < 8)
    ratio = short / len(sents)
    # Sweet spot: 20-40% short sentences
    return min(100.0, ratio * 250)


def human_score_v2(text: str) -> float:
    """
    Composite human-likeness score from linguistic signals.
    Returns 0-100 where 100 = maximally human-like.
    """
    burstiness     = _burstiness(text)          # sentence length variance
    contractions   = _contraction_density(text) # casual voice signal
    pronouns       = _pronoun_ratio(text)       # engaged/personal voice
    diversity      = _lexical_diversity(text)   # vocabulary breadth
    short_sents    = _short_sentence_ratio(text)# punchy rhythm

    # Weighted blend — burstiness and short sentences are strongest signals
    score = (
        0.30 * burstiness
      + 0.25 * short_sents
      + 0.20 * diversity
      + 0.15 * contractions
      + 0.10 * pronouns
    )
    return round(min(100.0, score), 1)


# ── Differentiation ────────────────────────────────────────────────────────────

def _unique_vocab_ratio(content: str, competitor_texts: list[str]) -> float:
    """
    What fraction of meaningful words in content are NOT in any competitor page?
    Higher = more differentiated vocabulary.
    Returns 0-100.
    """
    # Extract stems (simplified: just lowercase words > 4 chars)
    def vocab(text):
        return set(re.findall(r'\b[a-z]{5,}\b', text.lower()))

    content_words = vocab(content)
    if not content_words:
        return 50.0

    competitor_union = set()
    for ct in competitor_texts:
        competitor_union |= vocab(ct)

    unique = content_words - competitor_union
    ratio = len(unique) / len(content_words)
    return min(100.0, ratio * 200)  # scale: 50% unique words = score 100


def differentiation_v2(
    content: str,
    competitor_embeddings: list[np.ndarray],
    competitor_texts: list[str],
    intro_embedding: np.ndarray | None = None,
    competitor_intro_embeddings: list[np.ndarray] | None = None,
) -> float:
    """
    Differentiation score v2:
      50% — intro-level embedding diff (average competitor sim, not max)
      30% — unique vocabulary ratio
      20% — full-doc embedding diff (average sim)
    Returns 0-100 where 100 = maximally differentiated.
    """
    if not competitor_embeddings:
        return 80.0

    # Full-doc: use AVERAGE similarity (more variance than max)
    content_emb = embed(content)
    avg_full_sim = sum(cosine_similarity(content_emb, ce) for ce in competitor_embeddings) / len(competitor_embeddings)
    full_diff = max(0.0, (1.0 - avg_full_sim) * 100)

    # Intro-level diff
    if intro_embedding is not None and competitor_intro_embeddings:
        avg_intro_sim = sum(cosine_similarity(intro_embedding, ie) for ie in competitor_intro_embeddings) / len(competitor_intro_embeddings)
        intro_diff = max(0.0, (1.0 - avg_intro_sim) * 100)
    else:
        intro_diff = full_diff  # fallback

    # Unique vocabulary
    vocab_score = _unique_vocab_ratio(content, competitor_texts)

    score = 0.50 * intro_diff + 0.30 * vocab_score + 0.20 * full_diff
    return round(min(100.0, score), 1)


# ── Keyword proximity ──────────────────────────────────────────────────────────

def _keyword_term_frequency(content: str, keyword: str) -> float:
    """
    Literal keyword term presence score.
    Counts how many keyword words appear in the content, weighted by TF.
    Returns 0-100.
    """
    kw_words = set(re.findall(r'\b[a-z]{3,}\b', keyword.lower()))
    content_words = re.findall(r'\b[a-z]{3,}\b', content.lower())
    if not content_words or not kw_words:
        return 0.0

    word_counts = Counter(content_words)
    total = len(content_words)

    tf_score = 0.0
    for kw in kw_words:
        tf = word_counts.get(kw, 0) / total
        # Cap TF at 3% (keyword stuffing penalty beyond that)
        tf_score += min(tf, 0.03) / 0.03
    tf_score = (tf_score / len(kw_words)) * 100

    return round(min(100.0, tf_score), 1)


def keyword_proximity_v2(
    content: str,
    keyword: str,
    keyword_embedding: np.ndarray,
) -> float:
    """
    Keyword proximity v2: blend embedding cosine sim with literal term frequency.
    70% embedding sim + 30% term frequency.
    Returns 0-100.
    """
    content_emb = embed(content)
    kw_sim = cosine_similarity(content_emb, keyword_embedding)
    embedding_score = max(0.0, (kw_sim + 1) / 2 * 100)

    tf_score = _keyword_term_frequency(content, keyword)

    score = 0.70 * embedding_score + 0.30 * tf_score
    return round(min(100.0, score), 1)


# ── Composite scorer ───────────────────────────────────────────────────────────

def score_content_v2(
    content: str,
    keyword: str,
    keyword_embedding: np.ndarray,
    competitor_embeddings: list[np.ndarray],
    competitor_texts: list[str],
    competitor_intro_embeddings: list[np.ndarray] | None = None,
    weights: dict | None = None,
) -> dict:
    """
    Full v2 scorer. Returns dict with all sub-scores + composite.
    """
    if weights is None:
        weights = {"keyword_proximity": 0.40, "differentiation": 0.35, "human_score": 0.25}

    # Intro embedding for this content
    intro = content[:400]
    intro_emb = embed(intro)

    kw_prox  = keyword_proximity_v2(content, keyword, keyword_embedding)
    diff     = differentiation_v2(content, competitor_embeddings, competitor_texts, intro_emb, competitor_intro_embeddings)
    human    = human_score_v2(content)

    composite = (
        weights.get("keyword_proximity", 0.40) * kw_prox
      + weights.get("differentiation",   0.35) * diff
      + weights.get("human_score",        0.25) * human
    )

    return {
        "keyword_proximity": kw_prox,
        "differentiation":   diff,
        "human_score":       human,
        "composite":         round(composite, 1),
    }


def score_all_variants_v2(
    variants: list[str],
    keyword: str,
    keyword_embedding: np.ndarray,
    competitor_embeddings: list[np.ndarray],
    competitor_texts: list[str],
    competitor_intro_embeddings: list[np.ndarray] | None = None,
    weights: dict | None = None,
) -> list[dict]:
    """Score all variants, return sorted by composite desc."""
    results = []
    for i, content in enumerate(variants):
        print(f"  [scorer_v2] Variant {i+1}/{len(variants)}...")
        scores = score_content_v2(
            content, keyword, keyword_embedding,
            competitor_embeddings, competitor_texts,
            competitor_intro_embeddings, weights
        )
        print(f"    kw={scores['keyword_proximity']:.1f}  diff={scores['differentiation']:.1f}  "
              f"human={scores['human_score']:.1f}  → composite={scores['composite']:.1f}")
        results.append({"content": content, "scores": scores})
    results.sort(key=lambda x: x["scores"]["composite"], reverse=True)
    return results
