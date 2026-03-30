"""
detector.py — AI content detection using a local RoBERTa-based classifier.

Uses the OpenAI RoBERTa detector (roberta-base-openai-detector) via HuggingFace.
Returns probability that text is AI-generated (0.0 = human, 1.0 = AI).

Falls back to a heuristic scorer if transformers isn't available.
"""
import re

_pipeline = None
_pipeline_loaded = False


def _load_pipeline():
    global _pipeline, _pipeline_loaded
    if _pipeline_loaded:
        return _pipeline
    try:
        from transformers import pipeline
        print("  [detector] Loading RoBERTa AI detector (first run may download model)...")
        _pipeline = pipeline(
            "text-classification",
            model="roberta-base-openai-detector",
            device=-1,  # CPU
        )
        print("  [detector] Model loaded.")
    except Exception as e:
        print(f"  [detector] Could not load transformer model: {e}")
        print("  [detector] Falling back to heuristic detector.")
        _pipeline = None
    _pipeline_loaded = True
    return _pipeline


def detect_ai_probability(text: str) -> float:
    """
    Returns probability [0.0, 1.0] that text is AI-generated.
    Lower = more human-like.
    """
    pipe = _load_pipeline()

    if pipe is not None:
        try:
            # The model returns "Real" or "Fake" labels
            # "Fake" = AI-generated, "Real" = human-written
            chunk = text[:512]  # model max input
            result = pipe(chunk)[0]
            label = result["label"].upper()
            score = result["score"]
            if label == "FAKE":
                return score
            else:
                return 1.0 - score
        except Exception as e:
            print(f"  [detector] Inference error: {e}")

    # Heuristic fallback: score based on common AI tell-tale patterns
    return _heuristic_ai_score(text)


def _heuristic_ai_score(text: str) -> float:
    """
    Simple heuristic: penalize common AI writing patterns.
    Returns 0.0-1.0 (higher = more AI-like).
    """
    text_lower = text.lower()
    signals = 0
    total = 0

    # AI clichés
    ai_phrases = [
        "it's worth noting", "in the realm of", "dive into", "delve into",
        "it is important to note", "when it comes to", "in today's world",
        "in conclusion", "furthermore", "moreover", "in summary",
        "as a result", "it goes without saying", "rest assured",
        "as previously mentioned", "on the other hand", "in order to",
        "at the end of the day", "game-changer", "leverage", "utilize",
        "this ensures", "as an ai", "I don't have personal",
        "refreshingly honest", "embark on",
    ]
    for phrase in ai_phrases:
        total += 1
        if phrase in text_lower:
            signals += 1

    # Sentence length uniformity (AI tends to be uniform)
    sentences = re.split(r'[.!?]+', text)
    sentences = [s.strip() for s in sentences if len(s.strip()) > 10]
    if len(sentences) > 3:
        total += 1
        lengths = [len(s.split()) for s in sentences]
        avg = sum(lengths) / len(lengths)
        variance = sum((l - avg) ** 2 for l in lengths) / len(lengths)
        if variance < 20:  # low variance = uniform = AI-like
            signals += 1

    # Passive voice excess
    passive_count = len(re.findall(r'\b(is|are|was|were|be|been|being)\s+\w+ed\b', text_lower))
    word_count = len(text.split())
    if word_count > 0:
        total += 1
        passive_ratio = passive_count / word_count
        if passive_ratio > 0.05:
            signals += 1

    if total == 0:
        return 0.3  # neutral default
    return signals / total
