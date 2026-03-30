"""
scorer.py — Multi-objective scoring for generated content.

Score components:
  keyword_proximity  — How semantically close is the content to the target keyword? (0-100)
  differentiation    — How different is the content from the top-10 competing pages? (0-100)
  human_score        — How human-like is the content? 100 - AI detection probability * 100 (0-100)

Composite = weighted sum of all three.
"""
from embedder import embed, cosine_similarity, max_similarity_to_corpus
from detector import detect_ai_probability
import numpy as np


def score_content(
    content: str,
    keyword_embedding: np.ndarray,
    competitor_embeddings: list[np.ndarray],
    weights: dict,
) -> dict:
    """
    Score a piece of content against keyword and competitor embeddings.

    Returns dict:
      keyword_proximity  (0-100)
      differentiation    (0-100)
      human_score        (0-100)
      composite          (0-100)
    """
    # 1. Keyword proximity — cosine sim scaled to 0-100
    content_embedding = embed(content)
    kw_sim = cosine_similarity(content_embedding, keyword_embedding)
    keyword_proximity = max(0.0, (kw_sim + 1) / 2 * 100)  # scale [-1,1] → [0,100]

    # 2. Differentiation — 1 - max similarity to any competitor (scaled 0-100)
    if competitor_embeddings:
        max_comp_sim = max_similarity_to_corpus(content_embedding, competitor_embeddings)
        # max_comp_sim in [0,1]; lower = more differentiated
        differentiation = max(0.0, (1.0 - max_comp_sim) * 100)
    else:
        differentiation = 80.0  # no competitors = high differentiation by default

    # 3. Human score — 1 - AI detection probability
    ai_prob = detect_ai_probability(content)
    human_score = max(0.0, (1.0 - ai_prob) * 100)

    # Composite
    w = weights
    composite = (
        w.get("keyword_proximity", 0.40) * keyword_proximity
        + w.get("differentiation", 0.35) * differentiation
        + w.get("human_score", 0.25) * human_score
    )

    return {
        "keyword_proximity": round(keyword_proximity, 1),
        "differentiation": round(differentiation, 1),
        "human_score": round(human_score, 1),
        "composite": round(composite, 1),
    }


def score_all_variants(
    variants: list[str],
    keyword_embedding: np.ndarray,
    competitor_embeddings: list[np.ndarray],
    weights: dict,
) -> list[dict]:
    """Score all variants, return list of {content, scores} sorted by composite desc."""
    results = []
    for i, content in enumerate(variants):
        print(f"  [scorer] Scoring variant {i+1}/{len(variants)}...")
        scores = score_content(content, keyword_embedding, competitor_embeddings, weights)
        print(f"    kw={scores['keyword_proximity']:.1f}  diff={scores['differentiation']:.1f}  "
              f"human={scores['human_score']:.1f}  → composite={scores['composite']:.1f}")
        results.append({"content": content, "scores": scores})

    results.sort(key=lambda x: x["scores"]["composite"], reverse=True)
    return results
