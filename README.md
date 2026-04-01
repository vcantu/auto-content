# AutoContent

SEO content optimization loop. Like AutoLighthouse but for content — iteratively generates and scores articles to maximize keyword relevance, differentiation from competitors, and human-likeness.

## How it works

1. **Search** — DDG search for the target keyword, scrape top-10 ranking pages
2. **Embed** — Embed keyword + all competitor pages using OpenAI `text-embedding-3-small`
3. **Summarize** — Claude-Haiku summarizes each competitor's angle (to generate *away* from)
4. **Generate** — Claude-Sonnet generates N content variants, instructed to find a new angle
5. **Score** — Multi-objective scorer rates each variant:
   - `keyword_proximity` — cosine similarity to keyword embedding (0–100)
   - `differentiation` — 1 minus max similarity to any competitor (0–100)
   - `human_score` — 1 minus AI detection probability (0–100)
   - `composite` — weighted sum (default: 0.4 / 0.35 / 0.25)
6. **Persist** — Every variant's full content + scores saved. Best kept, rest used as history
7. **Iterate** — Loop feeds prior round results back into next generation prompt

## Quick start

### Run the optimization loop

```bash
cd ~/Documents/repos/auto-content
source .env && export OPENAI_API_KEY ANTHROPIC_API_KEY

# Basic run
python auto_content.py --keyword "nyc rat violation restaurants" --rounds 15 --variants 3

# Fast smoke test
python auto_content.py --keyword "restaurant health inspection boston" --rounds 2 --variants 1
```

### Score content with CLI

```bash
# Score a local markdown file
python cli.py score /path/to/content.md --keyword "restaurant health inspections"

# Score a URL
python cli.py score https://example.com/article --keyword "rat violations"

# Save results to JSON file
python cli.py score content.md --keyword "topic" -o results.json

# Customize number of competitors
python cli.py score content.md --keyword "topic" --competitors 20
```

The CLI output includes:
- **Composite score** — overall quality (0–100)
- **Keyword proximity** — semantic match to keyword (0–100)
- **Differentiation** — uniqueness vs competitors (0–100)
- **Human score** — natural language quality (0–100)
- **Recommendations** — actionable feedback for improvement

## CLI Usage

The `cli.py` tool scores any piece of content (URL or markdown file) against a keyword and competitor pages.

**Syntax:**
```bash
python cli.py score <url-or-file> --keyword "<keyword>" [--competitors N] [--output file.json]
```

**Arguments:**
- `<url-or-file>` — HTTP(S) URL or path to local markdown file
- `--keyword` — Target keyword to score against (required)
- `--competitors` — Number of competitor pages to fetch (default: 10)
- `--output` / `-o` — Write JSON results to file instead of stdout

**Example:**
```bash
# Score a Rats discovery page
python cli.py score https://ratradar.com/city/boston/restaurants --keyword "restaurant health violations boston" --competitors 10

# Score a local file and save results
python cli.py score best.md --keyword "nyc rat violations" -o score_results.json
```

**Output:**
```json
{
  "metadata": {
    "source": "URL: ratradar.com",
    "keyword": "restaurant health violations boston",
    "content_length": 8234
  },
  "scores": {
    "composite": 82.5,
    "keyword_proximity": 85.2,
    "differentiation": 78.3,
    "human_score": 86.1
  },
  "recommendations": [
    "✅ Excellent content — ready to publish"
  ]
}
```

## Output structure

```
results/
  <keyword_slug>/
    best.md              # Best content found so far
    best_scores.json     # Scores for best content
    history.json         # Full session history — every variant, every score, all rounds
    competitors.json     # Scraped competitor URLs + summaries
    variants/
      r001-v01.md        # Every single generated variant (full text)
      r001-v02.md
      r002-v01.md
      ...

runs/
  round-001-<timestamp>/
    round.json           # Round summary with all variant scores
    variant-01.md        # Full content per variant
    variant-02.md
    ...
```

## Dashboard

Open `dashboard/index.html` in a browser, then load the `history.json` from any results folder.

Shows:
- Score progression chart across all rounds + variants
- Full variant table with composite / KW / diff / human scores
- Competitor list with scraped angles

## Config (`config.yaml`)

```yaml
keyword: "restaurant health inspections chicago"
top_pages_count: 10        # How many competitor pages to scrape
variants_per_round: 3      # Variants to generate each round
max_rounds: 20

weights:
  keyword_proximity: 0.40
  differentiation:   0.35
  human_score:       0.25

content:
  min_words: 600
  max_words: 1200
  format: blog_post        # blog_post | page | snippet

voice_score_enabled: false
voice_sample_file: voice_samples.txt
```

## Voice samples

Create `voice_samples.txt` with 3–5 paragraphs of your actual writing, then set `voice_score_enabled: true` in config. The generator uses this as a style reference.

---

## Next steps

### Tier 1 — High-impact, ready to build

**Real AI detector (replaces heuristic)**
- Install `transformers` + `torch` and use `roberta-base-openai-detector` (OpenAI's own model)
- Current heuristic only catches surface-level AI patterns — the model catches subtler ones
- `pip install transformers torch` then uncomment model loading in `detector.py`

**Voice score dimension**
- Embed Viviano's actual blog posts + tweets as a "voice corpus"
- Add a 4th score: `voice_match = cosine_sim(content_embedding, voice_centroid)`
- Adds weight ~0.15, rebalances other weights
- Feed `voice_samples.txt` = 5–10 paragraphs of real posts

**Novel data bonus**
- Query Rats DB for real stats on the keyword's city/topic at generation time
- Inject into prompt: "use these actual stats: Chicago had 4,231 rodent violations in 2024..."
- Score bonus for content that includes facts not found in any competitor page

### Tier 2 — Structural improvements

**Keyword scout**
- Auto-generate keyword candidates from GSC low-hanging fruit
- Filter: impressions > 50, position > 10, click-through < 5% = "within reach" targets
- `gsc analytics ratradar.com 90 query` → rank by opportunity score
- Feed top 20 automatically into a queue

**Differentiation floor**
- If `differentiation < 40` after round 3, auto-reject the whole angle and restart
- Forces the loop to find truly novel takes, not just paraphrases

**Cross-keyword dedup**
- Track content centroid across all previously generated content for the site
- Penalize content too similar to things already published on Rats
- Prevents internal cannibalization

**Paragraph-level scoring**
- Currently scores the whole article — could score per-paragraph
- Identify which paragraphs are dragging down differentiation and regenerate only those
- Faster iterations, lower cost per round

### Tier 3 — Automation + publish pipeline

**Auto-publish to Rats Firebase blog**
- On score above threshold (composite > 75), auto-create Firebase blog draft
- Keep human approval gate before publishing
- `firebase_publisher.py` — write to Firestore with status = "draft"

**Keyword queue runner**
- `queue.yaml` — list of keywords to run overnight
- Each gets N rounds, results logged, best content drafted
- Morning report shows what was generated

**A/B ranking tracker**
- After publishing, track GSC position weekly for that keyword
- Feed back into learnings: did high-differentiation content actually rank better?
- Close the loop on the scoring model

**Competitor re-scrape on publish**
- Re-scrape top 10 right before publishing (competitors may have changed since first run)
- Re-score to confirm content is still differentiated
