#!/usr/bin/env python3
"""
cli.py — CLI interface for auto-content scoring.

Usage:
  python cli.py score <url-or-file> --keyword "restaurant health inspections"
  python cli.py score /path/to/content.md --keyword "rat violations"
"""

import argparse
import json
import sys
import os
from pathlib import Path
from urllib.parse import urlparse

from scraper import get_top_page_texts, extract_text
from embedder import embed, embed_batch
from scorer_v2 import score_content_v2


def load_content(url_or_file: str) -> tuple[str, str]:
    """
    Load content from URL or local markdown file.
    Returns (content, source_description).
    """
    # Check if it's a URL
    if url_or_file.startswith("http://") or url_or_file.startswith("https://"):
        print(f"🌐 Fetching content from URL: {url_or_file}")
        content = extract_text(url_or_file)
        if not content:
            print("❌ Failed to fetch or extract content from URL")
            sys.exit(1)
        domain = urlparse(url_or_file).netloc
        return content, f"URL: {domain}"

    # Check if it's a local file
    file_path = Path(url_or_file)
    if file_path.exists():
        print(f"📄 Loading content from file: {url_or_file}")
        try:
            content = file_path.read_text()
            if not content:
                print("❌ File is empty")
                sys.exit(1)
            return content, f"File: {url_or_file}"
        except Exception as e:
            print(f"❌ Failed to read file: {e}")
            sys.exit(1)

    print(f"❌ Invalid input: not a valid URL or file path")
    sys.exit(1)


def format_output(scores: dict, source: str, keyword: str, content_length: int) -> dict:
    """Format output as structured JSON with human-readable summary."""
    return {
        "metadata": {
            "source": source,
            "keyword": keyword,
            "content_length": content_length,
        },
        "scores": {
            "composite": scores["composite"],
            "keyword_proximity": scores["keyword_proximity"],
            "differentiation": scores["differentiation"],
            "human_score": scores["human_score"],
        },
        "recommendations": generate_recommendations(scores),
    }


def generate_recommendations(scores: dict) -> list[str]:
    """Generate actionable recommendations based on scores."""
    recommendations = []

    # Keyword proximity recommendations
    if scores["keyword_proximity"] < 60:
        recommendations.append(
            "🔍 Low keyword proximity: incorporate keyword terms more naturally in intro/headings"
        )
    elif scores["keyword_proximity"] < 80:
        recommendations.append(
            "🔍 Moderate keyword proximity: strengthen semantic connection to the keyword"
        )

    # Differentiation recommendations
    if scores["differentiation"] < 50:
        recommendations.append(
            "📊 Low differentiation: find a new angle or unique data that competitors don't cover"
        )
    elif scores["differentiation"] < 70:
        recommendations.append(
            "📊 Moderate differentiation: add more unique vocabulary or original insights"
        )

    # Human score recommendations
    if scores["human_score"] < 50:
        recommendations.append(
            "🤖 Low human score: add more conversational tone, contractions, punchy sentences"
        )
    elif scores["human_score"] < 70:
        recommendations.append(
            "🤖 Moderate human score: improve sentence variety and natural voice"
        )

    # Composite score recommendations
    composite = scores["composite"]
    if composite >= 85:
        recommendations.append("✅ Excellent content — ready to publish")
    elif composite >= 75:
        recommendations.append("✅ Good content — minor tweaks recommended")
    elif composite >= 60:
        recommendations.append("⚠️  Fair content — consider revisions before publishing")
    else:
        recommendations.append("❌ Poor content — significant revision needed")

    return recommendations


def score_command(args):
    """Execute the score subcommand."""
    # Load content
    content, source = load_content(args.target)

    if not args.keyword:
        print("❌ --keyword is required")
        sys.exit(1)

    keyword = args.keyword
    print(f"\n🎯 Keyword: {keyword!r}")
    print(f"📝 Content length: {len(content)} characters / {len(content.split())} words\n")

    # Fetch competitor pages
    print("🔍 Fetching competitor pages...")
    competitors = get_top_page_texts(keyword, num_results=args.competitors)

    if not competitors:
        print("⚠️  No competitors found, using default baseline")
        competitor_texts = []
        competitor_embeddings = []
        competitor_intro_embeddings = []
    else:
        print(f"✓ Found {len(competitors)} competitors\n")
        competitor_texts = [c["text"] for c in competitors]

        # Embed everything
        print("📐 Embedding keyword and competitors...")
        keyword_embedding = embed(keyword)

        print("  Embedding competitor pages...")
        competitor_embeddings = embed_batch(competitor_texts)

        # Intro embeddings for differentiation scoring
        intros = [c["text"][:400] for c in competitors]
        competitor_intro_embeddings = embed_batch(intros)

    # Score the content
    print("\n📊 Scoring content...")
    scores = score_content_v2(
        content=content,
        keyword=keyword,
        keyword_embedding=embed(keyword),
        competitor_embeddings=competitor_embeddings,
        competitor_texts=competitor_texts,
        competitor_intro_embeddings=competitor_intro_embeddings if competitor_intro_embeddings else None,
    )

    # Format and output results
    output = format_output(scores, source, keyword, len(content))

    # Print human-readable summary
    print("\n" + "="*60)
    print("  SCORES")
    print("="*60)
    print(f"  Composite:          {scores['composite']:.1f}/100")
    print(f"  Keyword Proximity:  {scores['keyword_proximity']:.1f}/100")
    print(f"  Differentiation:    {scores['differentiation']:.1f}/100")
    print(f"  Human Score:        {scores['human_score']:.1f}/100")
    print("\n" + "="*60)
    print("  RECOMMENDATIONS")
    print("="*60)
    for rec in output["recommendations"]:
        print(f"  {rec}")
    print("="*60 + "\n")

    # Output JSON
    if args.output:
        output_path = Path(args.output)
        output_path.write_text(json.dumps(output, indent=2))
        print(f"✓ Results saved to: {args.output}\n")
    else:
        print(json.dumps(output, indent=2))


def main():
    parser = argparse.ArgumentParser(
        description="AutoContent CLI — score content against keyword and competitors"
    )
    subparsers = parser.add_subparsers(dest="command", help="Command to run")

    # Score subcommand
    score_parser = subparsers.add_parser(
        "score",
        help="Score content from a URL or markdown file"
    )
    score_parser.add_argument(
        "target",
        help="URL or path to markdown file to score"
    )
    score_parser.add_argument(
        "--keyword",
        required=True,
        help="Target keyword to score against"
    )
    score_parser.add_argument(
        "--competitors",
        type=int,
        default=10,
        help="Number of competitor pages to fetch (default: 10)"
    )
    score_parser.add_argument(
        "--output", "-o",
        help="Output file for JSON results (default: stdout)"
    )
    score_parser.set_defaults(func=score_command)

    # Parse arguments
    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        sys.exit(1)

    # Execute command
    try:
        args.func(args)
    except KeyboardInterrupt:
        print("\n⚠️  Interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
