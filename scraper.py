"""
scraper.py — Fetch top N Google results for a keyword and extract their text.
"""
import time
import random
import requests
from bs4 import BeautifulSoup

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/122.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
}

SKIP_DOMAINS = {
    "google.com", "youtube.com", "facebook.com", "twitter.com",
    "instagram.com", "linkedin.com", "reddit.com", "wikipedia.org",
}


def search_top_urls(keyword: str, num_results: int = 10) -> list[str]:
    """
    Return top N organic URLs for a keyword using DuckDuckGo.
    """
    try:
        from ddgs import DDGS
        urls = []
        with DDGS() as ddgs:
            for result in ddgs.text(keyword, max_results=num_results * 2):
                url = result.get("href", "")
                if not url:
                    continue
                try:
                    domain = url.split("/")[2].replace("www.", "")
                except IndexError:
                    continue
                if any(skip in domain for skip in SKIP_DOMAINS):
                    continue
                urls.append(url)
                if len(urls) >= num_results:
                    break
        return urls
    except Exception as e:
        print(f"  [scraper] DuckDuckGo search failed: {e}")
        return []


def extract_text(url: str, timeout: int = 10) -> str:
    """Fetch a URL and extract its main readable text."""
    try:
        resp = requests.get(url, headers=HEADERS, timeout=timeout)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")

        # Remove noise
        for tag in soup(["script", "style", "nav", "footer", "header", "aside", "form"]):
            tag.decompose()

        # Try article/main first, then fall back to body
        main = soup.find("article") or soup.find("main") or soup.find("body")
        if not main:
            return ""

        text = main.get_text(separator=" ", strip=True)
        # Normalize whitespace
        return " ".join(text.split())[:10000]
    except Exception as e:
        print(f"  [scraper] Failed to fetch {url}: {e}")
        return ""


def get_top_page_texts(keyword: str, num_results: int = 10) -> list[dict]:
    """
    Search for keyword, scrape each result.
    Returns list of {url, text} dicts (empty text entries are filtered out).
    """
    print(f"  [scraper] Searching for: {keyword!r}")
    urls = search_top_urls(keyword, num_results)
    print(f"  [scraper] Found {len(urls)} URLs")

    pages = []
    for url in urls:
        print(f"  [scraper] Fetching: {url}")
        text = extract_text(url)
        if len(text) > 200:
            pages.append({"url": url, "text": text})
        time.sleep(random.uniform(0.5, 1.5))

    print(f"  [scraper] Successfully scraped {len(pages)} pages")
    return pages
