"""
generator.py — Content generation using the Claude API.
Produces variants designed to target a keyword while avoiding competitor patterns.
"""
import os
import anthropic

_client = None


def _get_client():
    global _client
    if _client is None:
        _client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    return _client


def build_system_prompt(voice_samples: str | None = None) -> str:
    base = """You are a content writer who creates original, data-driven articles for ratradar.com —
a site that tracks restaurant health inspections and rat sightings across US cities.

Your writing style:
- Concrete and specific. Real numbers, real violations, real restaurants.
- Conversational but authoritative. Not marketing copy.
- Short sentences. No walls of text.
- No hashtags. No em-dashes.
- Never use: "delve into", "dive into", "it's worth noting", "in the realm of",
  "game-changer", "leverage", "utilize", "refreshingly", "embark".
- Write like a sharp developer-journalist who cares about public health data.
- Use actual data when provided. Do not make up statistics.
"""
    if voice_samples:
        base += f"\n\nReference voice samples from the site author:\n{voice_samples}\n"
    return base


def build_generation_prompt(
    keyword: str,
    competitor_summaries: list[str],
    round_num: int,
    history_notes: str = "",
    format: str = "blog_post",
    min_words: int = 600,
    max_words: int = 1200,
) -> str:
    competitors_block = ""
    if competitor_summaries:
        competitors_block = "\n\nExisting top-ranking pages cover these angles:\n"
        for i, summary in enumerate(competitor_summaries[:5], 1):
            competitors_block += f"{i}. {summary[:300]}\n"
        competitors_block += "\nDo NOT repeat these angles. Find a different entry point."

    history_block = f"\n\nPrevious attempts context:\n{history_notes}" if history_notes else ""

    format_instructions = {
        "blog_post": f"Write a blog post ({min_words}-{max_words} words)",
        "page": f"Write a city/category landing page ({min_words}-{max_words} words)",
        "snippet": f"Write a focused snippet ({min_words//2}-{min_words} words)",
    }.get(format, f"Write content ({min_words}-{max_words} words)")

    return f"""{format_instructions} targeting the keyword: "{keyword}"

Requirements:
- The content should clearly and naturally target: "{keyword}"
- Find an angle that NO current top-ranking page takes
- Include real, specific facts and data about this topic
- Write in a way that feels distinctly human — personal, opinionated, specific
- Use concrete examples, not generic statements
- Structure: strong hook, real data/story, actionable takeaways{competitors_block}{history_block}

Output ONLY the article content. No meta-commentary. No "Here's the article:" preamble.
Start directly with the title or first line."""


def generate_variants(
    keyword: str,
    competitor_summaries: list[str],
    round_num: int,
    num_variants: int = 3,
    history_notes: str = "",
    format: str = "blog_post",
    min_words: int = 600,
    max_words: int = 1200,
    voice_samples: str | None = None,
) -> list[str]:
    """Generate N content variants for the given keyword."""
    client = _get_client()
    system = build_system_prompt(voice_samples)
    variants = []

    for i in range(num_variants):
        # Vary the prompt slightly for each variant to get diversity
        extra = ""
        if i == 1:
            extra = "\n\nFor this variant, lead with a surprising or counterintuitive fact."
        elif i == 2:
            extra = "\n\nFor this variant, structure around a specific recent real-world example or story."

        prompt = build_generation_prompt(
            keyword, competitor_summaries, round_num,
            history_notes, format, min_words, max_words
        ) + extra

        try:
            resp = client.messages.create(
                model="claude-sonnet-4-6",
                max_tokens=2048,
                system=system,
                messages=[{"role": "user", "content": prompt}],
            )
            variants.append(resp.content[0].text)
        except Exception as e:
            print(f"  [generator] Variant {i+1} failed: {e}")
            variants.append("")

    return [v for v in variants if v]


def summarize_page(text: str) -> str:
    """Summarize a competitor page text into a short description of its angle."""
    client = _get_client()
    try:
        resp = client.messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=150,
            messages=[{
                "role": "user",
                "content": f"In 2 sentences, what angle/topic does this article take? Be specific.\n\n{text[:3000]}"
            }],
        )
        return resp.content[0].text.strip()
    except Exception:
        return text[:200]
