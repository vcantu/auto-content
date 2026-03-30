"""
rescore.py — Rescore all existing variants from a history.json using scorer_v2.

Usage:
  python rescore.py results/nyc_restaurant_rat_violations_health_inspections/

Outputs:
  rescore_v2.json — full results with v1 vs v2 comparison per variant
  rescore_v2_summary.txt — printed table
"""
import sys, json, os
from pathlib import Path
from embedder import embed, embed_batch
from scorer_v2 import score_content_v2

def main():
    if len(sys.argv) < 2:
        print("Usage: python rescore.py <results_dir>")
        sys.exit(1)

    results_dir = Path(sys.argv[1])
    history_file = results_dir / "history.json"
    variants_dir = results_dir / "variants"
    competitors_file = results_dir / "competitors.json"

    if not history_file.exists():
        print(f"No history.json in {results_dir}")
        sys.exit(1)

    history = json.loads(history_file.read_text())
    keyword = history["keyword"]
    weights = history.get("weights", {"keyword_proximity": 0.40, "differentiation": 0.35, "human_score": 0.25})

    print(f"\nKeyword: {keyword!r}")
    print(f"Variants to rescore: {len(history['all_variants'])}")

    # Load competitor data
    competitors = json.loads(competitors_file.read_text()) if competitors_file.exists() else []
    competitor_texts = [c.get("text", "")[:3000] for c in competitors if c.get("text")]
    print(f"Competitors: {len(competitor_texts)}")

    # Embed keyword + competitors
    print("\nEmbedding keyword + competitors...")
    keyword_embedding = embed(keyword)
    competitor_embeddings = embed_batch(competitor_texts) if competitor_texts else []

    # Competitor intro embeddings (first 400 chars of each)
    competitor_intros = [t[:400] for t in competitor_texts]
    competitor_intro_embeddings = embed_batch(competitor_intros) if competitor_intros else []

    # Load and rescore all variant files
    print("\nRescoring variants...\n")
    print(f"{'ID':10s}  {'V1 comp':8s}  {'V2 comp':8s}  {'Δ':6s}  {'V2 kw':6s}  {'V2 diff':8s}  {'V2 human':8s}  Headline")
    print("─" * 110)

    results = []
    v1_composites = []
    v2_composites = []

    for av in history["all_variants"]:
        rid = av["round"]
        vid = av["variant"]
        fname = variants_dir / f"r{rid:03d}-v{vid:02d}.md"

        if not fname.exists():
            print(f"  [!] Missing: {fname}")
            continue

        content = fname.read_text()
        v1_scores = av["scores"]

        # Rescore with v2
        v2_scores = score_content_v2(
            content=content,
            keyword=keyword,
            keyword_embedding=keyword_embedding,
            competitor_embeddings=competitor_embeddings,
            competitor_texts=competitor_texts,
            competitor_intro_embeddings=competitor_intro_embeddings,
            weights=weights,
        )

        v1_c = v1_scores["composite"]
        v2_c = v2_scores["composite"]
        delta = v2_c - v1_c
        headline = av.get("content_preview", "")[:60].split("\n")[0].strip("# ").strip()

        delta_str = f"+{delta:.1f}" if delta > 0 else f"{delta:.1f}"
        print(f"R{rid:02d}·V{vid:02d}    {v1_c:6.1f}    {v2_c:6.1f}   {delta_str:>6s}  "
              f"{v2_scores['keyword_proximity']:5.1f}   {v2_scores['differentiation']:6.1f}   "
              f"{v2_scores['human_score']:6.1f}   {headline}")

        results.append({
            "round": rid,
            "variant": vid,
            "is_round_best": av.get("is_round_best", False),
            "is_session_best": av.get("is_session_best", False),
            "v1_scores": v1_scores,
            "v2_scores": v2_scores,
            "delta": round(v2_c - v1_c, 1),
            "headline": headline,
            "word_count": av.get("word_count", 0),
        })
        v1_composites.append(v1_c)
        v2_composites.append(v2_c)

    # Summary stats
    print("\n" + "─" * 110)
    print(f"\n{'':10s}  {'V1':>8s}  {'V2':>8s}  {'Δ':>6s}")
    print(f"{'Mean':10s}  {sum(v1_composites)/len(v1_composites):8.1f}  {sum(v2_composites)/len(v2_composites):8.1f}")
    print(f"{'Min':10s}  {min(v1_composites):8.1f}  {min(v2_composites):8.1f}")
    print(f"{'Max':10s}  {max(v1_composites):8.1f}  {max(v2_composites):8.1f}")

    v1_var = sum((x - sum(v1_composites)/len(v1_composites))**2 for x in v1_composites) / len(v1_composites)
    v2_var = sum((x - sum(v2_composites)/len(v2_composites))**2 for x in v2_composites) / len(v2_composites)
    import math
    print(f"{'Std dev':10s}  {math.sqrt(v1_var):8.2f}  {math.sqrt(v2_var):8.2f}  ← higher = more signal")

    # Sort by v2 composite to show new ranking
    results.sort(key=lambda x: x["v2_scores"]["composite"], reverse=True)
    print("\nTop 5 by V2 score:")
    for r in results[:5]:
        print(f"  R{r['round']:02d}·V{r['variant']:02d}  v2={r['v2_scores']['composite']:.1f}  v1={r['v1_scores']['composite']:.1f}  {r['headline'][:70]}")

    # Save
    out = {
        "keyword": keyword,
        "v1_stats": {"mean": sum(v1_composites)/len(v1_composites), "min": min(v1_composites), "max": max(v1_composites), "std": math.sqrt(v1_var)},
        "v2_stats": {"mean": sum(v2_composites)/len(v2_composites), "min": min(v2_composites), "max": max(v2_composites), "std": math.sqrt(v2_var)},
        "variants": results,
    }
    out_file = results_dir / "rescore_v2.json"
    out_file.write_text(json.dumps(out, indent=2))
    print(f"\nSaved: {out_file}")

if __name__ == "__main__":
    main()
