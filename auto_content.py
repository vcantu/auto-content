"""
auto_content.py — AutoContent optimization loop.

Finds keywords, scrapes top-10 competitors, then iteratively generates and scores
content variants to maximize: keyword proximity + differentiation + human-likeness.

Usage:
  python auto_content.py --keyword "restaurant health inspections chicago" --rounds 20
  python auto_content.py --keyword "rat violations nyc restaurants" --rounds 10 --variants 3
"""
import argparse
import json
import os
import sys
import yaml
from datetime import datetime
from pathlib import Path

from scraper import get_top_page_texts
from embedder import embed, embed_batch
from scorer import score_all_variants
from generator import generate_variants, summarize_page


def load_config(path: str = "config.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def build_history_notes(history: list[dict]) -> str:
    if not history:
        return ""
    notes = []
    for entry in history[-5:]:  # last 5 rounds
        result = entry["result"]
        composite = entry["scores"]["composite"]
        notes.append(f"Round {entry['round']}: {result} (composite={composite:.1f}) — {entry['angle']}")
    return "\n".join(notes)


def run(keyword: str, config: dict, max_rounds: int, variants_per_round: int):
    results_dir = Path(config.get("results_dir", "results")) / keyword.replace(" ", "_")[:60]
    runs_dir = Path(config.get("runs_dir", "runs"))
    results_dir.mkdir(parents=True, exist_ok=True)
    runs_dir.mkdir(parents=True, exist_ok=True)

    weights = config.get("weights", {
        "keyword_proximity": 0.40,
        "differentiation": 0.35,
        "human_score": 0.25,
    })

    content_cfg = config.get("content", {})
    fmt = content_cfg.get("format", "blog_post")
    min_words = content_cfg.get("min_words", 600)
    max_words = content_cfg.get("max_words", 1200)

    voice_samples = None
    voice_file = config.get("voice_sample_file")
    if config.get("voice_score_enabled") and voice_file and Path(voice_file).exists():
        voice_samples = Path(voice_file).read_text()

    print(f"\n{'='*60}")
    print(f"  AutoContent — keyword: {keyword!r}")
    print(f"  max_rounds={max_rounds}  variants_per_round={variants_per_round}")
    print(f"{'='*60}\n")

    # Step 1: Scrape top-10 pages
    print("🔍 Scraping top-10 competing pages...")
    pages = get_top_page_texts(keyword, num_results=config.get("top_pages_count", 10))

    if not pages:
        print("❌ No pages scraped — check internet connection or search quota.")
        sys.exit(1)

    # Step 2: Embed keyword + competitor pages
    print(f"\n📐 Embedding keyword and {len(pages)} competitor pages...")
    keyword_embedding = embed(keyword)

    page_texts = [p["text"] for p in pages]
    competitor_embeddings = embed_batch(page_texts)

    # Step 3: Summarize competitor angles (used to guide generation away from them)
    print("\n📋 Summarizing competitor angles...")
    competitor_summaries = []
    for i, page in enumerate(pages[:5]):
        summary = summarize_page(page["text"])
        print(f"  {i+1}. {page['url'][:60]} → {summary[:80]}")
        competitor_summaries.append(summary)

    # Save competitor data
    competitor_data = [
        {"url": p["url"], "text": p["text"][:500], "summary": competitor_summaries[i] if i < len(competitor_summaries) else ""}
        for i, p in enumerate(pages)
    ]
    (results_dir / "competitors.json").write_text(json.dumps(competitor_data, indent=2))

    # Step 4: Optimization loop
    best_content = None
    best_composite = 0.0
    best_scores = {}
    history = []
    all_variants = []  # full history of every variant ever generated

    # Aggregate history file path (append across runs)
    history_file = results_dir / "history.json"

    print(f"\n🔄 Starting optimization loop ({max_rounds} rounds)...\n")

    for round_num in range(1, max_rounds + 1):
        print(f"\n{'─'*60}")
        print(f"  Round {round_num}/{max_rounds}  (best composite: {best_composite:.1f})")
        print(f"{'─'*60}")

        run_dir = runs_dir / f"round-{round_num:03d}-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
        run_dir.mkdir(parents=True, exist_ok=True)

        history_notes = build_history_notes(history)

        print(f"\n✍️  Generating {variants_per_round} variant(s)...")
        variants = generate_variants(
            keyword=keyword,
            competitor_summaries=competitor_summaries,
            round_num=round_num,
            num_variants=variants_per_round,
            history_notes=history_notes,
            format=fmt,
            min_words=min_words,
            max_words=max_words,
            voice_samples=voice_samples,
        )

        if not variants:
            print("  [!] No variants generated — skipping round.")
            continue

        print(f"\n📊 Scoring {len(variants)} variant(s)...")
        scored = score_all_variants(variants, keyword_embedding, competitor_embeddings, weights)

        # Best variant this round
        best_this_round = scored[0]
        composite_this_round = best_this_round["scores"]["composite"]

        # Save all variant full content to the run directory
        for vi, sv in enumerate(scored):
            (run_dir / f"variant-{vi+1:02d}.md").write_text(sv["content"])

        # Save round summary (full content included)
        round_data = {
            "round": round_num,
            "keyword": keyword,
            "timestamp": datetime.now().isoformat(),
            "variants": [
                {
                    "rank": vi + 1,
                    "scores": sv["scores"],
                    "word_count": len(sv["content"].split()),
                    "content_file": f"variant-{vi+1:02d}.md",
                    "content_preview": sv["content"][:300],
                }
                for vi, sv in enumerate(scored)
            ],
            "best_composite": composite_this_round,
            "is_new_best": composite_this_round > best_composite,
        }
        (run_dir / "round.json").write_text(json.dumps(round_data, indent=2))

        # Track every variant in the session-level aggregate
        for vi, sv in enumerate(scored):
            all_variants.append({
                "round": round_num,
                "variant": vi + 1,
                "timestamp": datetime.now().isoformat(),
                "scores": sv["scores"],
                "word_count": len(sv["content"].split()),
                "is_round_best": vi == 0,
                "is_session_best": False,  # updated below
                "content_preview": sv["content"][:300],
                "content": sv["content"],
            })

        # Check if it's the best overall
        if composite_this_round > best_composite:
            delta = composite_this_round - best_composite
            best_composite = composite_this_round
            best_content = best_this_round["content"]
            best_scores = best_this_round["scores"]
            print(f"\n  ✅ NEW BEST: composite={best_composite:.1f} (+{delta:.1f})")

            # Mark this variant as session best in all_variants
            all_variants[-len(scored)]["is_session_best"] = True

            # Save best content and scores
            (results_dir / "best.md").write_text(best_content)
            (results_dir / "best_scores.json").write_text(json.dumps(best_scores, indent=2))

            history.append({
                "round": round_num,
                "result": "win",
                "scores": best_scores,
                "angle": best_this_round["content"][:100].replace("\n", " "),
            })
        else:
            print(f"\n  — No improvement (composite={composite_this_round:.1f}, best={best_composite:.1f})")
            history.append({
                "round": round_num,
                "result": "no_improvement",
                "scores": best_this_round["scores"],
                "angle": best_this_round["content"][:100].replace("\n", " "),
            })

        # Persist full history after every round (safe to interrupt)
        session_history = {
            "keyword": keyword,
            "started": history[0].get("timestamp", datetime.now().isoformat()) if history else datetime.now().isoformat(),
            "updated": datetime.now().isoformat(),
            "rounds_completed": round_num,
            "max_rounds": max_rounds,
            "best_composite": best_composite,
            "best_scores": best_scores,
            "weights": weights,
            "competitors": [{"url": p["url"], "summary": competitor_summaries[i] if i < len(competitor_summaries) else ""} for i, p in enumerate(pages)],
            "round_history": history,
            "all_variants": [{k: v for k, v in av.items() if k != "content"} for av in all_variants],
        }
        history_file.write_text(json.dumps(session_history, indent=2))

        # Save full content separately indexed by round+variant
        variants_dir = results_dir / "variants"
        variants_dir.mkdir(exist_ok=True)
        for av in all_variants:
            fname = f"r{av['round']:03d}-v{av['variant']:02d}.md"
            if not (variants_dir / fname).exists():
                (variants_dir / fname).write_text(av["content"])

    # Final summary
    print(f"\n{'='*60}")
    print(f"  AutoContent complete.")
    print(f"  Rounds: {max_rounds}  Best composite: {best_composite:.1f}")
    print(f"  Scores: {best_scores}")
    print(f"  Output: {results_dir / 'best.md'}")
    print(f"{'='*60}\n")

    if best_content:
        print("\n--- BEST CONTENT PREVIEW ---")
        print(best_content[:800])
        print("...\n" if len(best_content) > 800 else "\n")

    return {
        "keyword": keyword,
        "best_composite": best_composite,
        "best_scores": best_scores,
        "output_file": str(results_dir / "best.md"),
    }


def main():
    parser = argparse.ArgumentParser(description="AutoContent — SEO content optimization loop")
    parser.add_argument("--keyword", type=str, help="Target keyword (overrides config.yaml)")
    parser.add_argument("--rounds", type=int, help="Max optimization rounds")
    parser.add_argument("--variants", type=int, help="Variants per round")
    parser.add_argument("--config", type=str, default="config.yaml", help="Config file path")
    args = parser.parse_args()

    config = load_config(args.config)

    keyword = args.keyword or config.get("keyword", "restaurant health inspections")
    max_rounds = args.rounds or config.get("max_rounds", 20)
    variants_per_round = args.variants or config.get("variants_per_round", 3)

    run(keyword, config, max_rounds, variants_per_round)


if __name__ == "__main__":
    main()
