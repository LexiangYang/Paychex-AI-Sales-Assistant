"""
Paychex Products JSON Cleaner
==============================
Task 2b prep: Clean and standardize the scraped JSON for vectorization.

Cleaning steps:
1. Remove marketing/CTA noise (phone numbers, "Get Quote", footer boilerplate)
2. Remove duplicate content entries
3. Truncate excessively long pages (keep meaningful content)
4. Standardize fields and add useful metadata
5. Remove repeated section text within each entry
6. Output a clean JSON ready for chunking + vectorization

Usage:
    python clean_json.py
"""

import json
import re
import hashlib
from pathlib import Path

INPUT_JSON = "paychex_products.json"
OUTPUT_JSON = "paychex_products_clean.json"


# ============================================================
# Noise patterns to remove from content
# ============================================================

# Marketing CTAs and boilerplate
CTA_PATTERNS = [
    # Phone numbers and sales CTAs
    r"Reach a sales representative today at\s*\(?\d{3}\)?[\s\-]?\d{3}[\s\-]?\d{4}\.?",
    r"Call\s*\(?\d{3}\)?[\s\-]?\d{3}[\s\-]?\d{4}",
    r"\(?\d{3}\)?[\s\-]?\d{3}[\s\-]?\d{4}",
    # CTA buttons/links
    r"Get (?:Your |a )?(?:Free )?Quote\s*(?:Now)?",
    r"Get (?:a )?Quote Now",
    r"Let's Get Started",
    r"Start Tour",
    r"See Plans",
    r"View (?:Payroll )?Plans",
    r"View (?:Our )?Integrations",
    r"View Solutions By Industry",
    r"View Packages",
    r"Request Pricing",
    r"Find Your Solution",
    r"Get the App",
    r"Compare (?:Small Business )?Payroll Options",
    r"Need help choosing\?",
    r"or\s*take our quiz\.",
]

# Footer/boilerplate patterns
FOOTER_PATTERNS = [
    r"Join Approximately\s*800,000 Customers and Get Help Managing HR, Payroll, and Benefits.*",
    r"Join Approximately800,000 Customers.*?(?:Request Pricing|Find Your Solution).*",
    # Article/blog link patterns at page bottom
    r"(?:Payroll|Human Resources|Benefits|Insurance|Business|Hiring|Tax)•Article•\d+\s*min\.?\s*Read",
    r"(?:Payroll|Human Resources|Benefits|Insurance|Business|Hiring|Tax)\s*•\s*Article\s*•",
]

# Repeated UI elements
UI_NOISE = [
    r"Most Popular",
    r"Featured Services:",
    r"HeadingFlexible Packages.*?extras you don't use\.",
    r"Heading[A-Z]",  # Broken heading artifacts like "HeadingOther"
]


def clean_content(text: str) -> str:
    """Remove noise from page content."""

    # Remove CTA patterns
    for pattern in CTA_PATTERNS:
        text = re.sub(pattern, "", text, flags=re.IGNORECASE)

    # Remove footer boilerplate
    for pattern in FOOTER_PATTERNS:
        text = re.sub(pattern, "", text, flags=re.DOTALL | re.IGNORECASE)

    # Remove UI noise
    for pattern in UI_NOISE:
        text = re.sub(pattern, "", text, flags=re.IGNORECASE)

    # Clean up "Heading" artifacts (e.g., "HeadingOther Solutions")
    text = re.sub(r"Heading([A-Z])", r"\1", text)

    # Remove repeated consecutive sentences (common scraping artifact)
    # Pattern: same sentence appearing twice in a row
    sentences = text.split(".")
    deduped = []
    prev = None
    for s in sentences:
        s_clean = s.strip()
        if s_clean and s_clean != prev:
            deduped.append(s_clean)
        prev = s_clean
    text = ". ".join(deduped)
    if text and not text.endswith("."):
        text += "."

    # Clean up whitespace
    text = re.sub(r"\n\s*\n\s*\n+", "\n\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = text.strip()

    return text


def truncate_if_needed(text: str, max_chars: int = 50000) -> str:
    """
    Truncate excessively long content.
    Some pages have 100k-300k chars which is mostly repeated/expanded content.
    Keep the first max_chars which typically contain the core product info.
    """
    if len(text) <= max_chars:
        return text

    # Try to cut at a sentence boundary
    truncated = text[:max_chars]
    last_period = truncated.rfind(".")
    if last_period > max_chars * 0.8:
        truncated = truncated[: last_period + 1]

    return truncated


def extract_key_features(content: str) -> list:
    """Extract key product features/bullet points from content."""
    features = []
    # Look for common feature patterns
    feature_patterns = [
        r"(?:^|\n)[-•]\s*(.+?)(?:\n|$)",
        r"(?:Features?|Benefits?|Includes?|Provides?):\s*(.+?)(?:\n\n|$)",
    ]
    for pattern in feature_patterns:
        matches = re.findall(pattern, content, re.MULTILINE)
        features.extend([m.strip() for m in matches if len(m.strip()) > 10])

    return features[:20]  # Cap at 20 features


def compute_content_hash(content: str) -> str:
    """Generate hash for deduplication."""
    # Use first 1000 chars for hash (to catch near-duplicates)
    normalized = re.sub(r"\s+", " ", content[:1000]).lower().strip()
    return hashlib.md5(normalized.encode()).hexdigest()


def clean_and_structure(data: list) -> list:
    """Main cleaning pipeline."""
    cleaned = []
    seen_hashes = set()
    seen_urls = set()

    for entry in data:
        url = entry["url"].rstrip("/")

        # Skip duplicate URLs
        if url in seen_urls:
            print(f"  [SKIP] Duplicate URL: {url}")
            continue
        seen_urls.add(url)

        # Clean content
        content = clean_content(entry["content"])

        # Truncate very long pages
        original_len = len(content)
        content = truncate_if_needed(content, max_chars=50000)
        was_truncated = len(content) < original_len

        # Skip if content too short after cleaning
        if len(content) < 100:
            print(f"  [SKIP] Too short after cleaning: {entry['title']}")
            continue

        # Check for near-duplicate content
        content_hash = compute_content_hash(content)
        if content_hash in seen_hashes:
            print(f"  [SKIP] Near-duplicate content: {entry['title']}")
            continue
        seen_hashes.add(content_hash)

        # Build clean entry
        clean_entry = {
            "url": url,
            "title": entry["title"].strip(),
            "meta_description": entry.get("meta_description", "").strip(),
            "category": entry["category"],
            "content": content,
            "content_length": len(content),
            "was_truncated": was_truncated,
            "scraped_at": entry.get("scraped_at", ""),
        }

        cleaned.append(clean_entry)

    return cleaned


def print_summary(original: list, cleaned: list):
    """Print cleaning summary."""
    print(f"\n{'=' * 60}")
    print("JSON Cleaning Summary")
    print(f"{'=' * 60}")
    print(f"  Original entries:  {len(original)}")
    print(f"  Cleaned entries:   {len(cleaned)}")
    print(f"  Removed:           {len(original) - len(cleaned)}")

    # Content stats
    orig_total = sum(len(d["content"]) for d in original)
    clean_total = sum(d["content_length"] for d in cleaned)
    print(f"\n  Original total chars:  {orig_total:,}")
    print(f"  Cleaned total chars:   {clean_total:,}")
    print(f"  Reduction:             {(1 - clean_total / orig_total) * 100:.1f}%")

    # Truncated entries
    truncated = sum(1 for d in cleaned if d["was_truncated"])
    print(f"\n  Truncated entries:     {truncated}")

    # Category distribution
    cats = {}
    for d in cleaned:
        cats[d["category"]] = cats.get(d["category"], 0) + 1
    print(f"\n  Categories:")
    for cat, count in sorted(cats.items(), key=lambda x: -x[1]):
        print(f"    {cat}: {count}")


def main():
    print("Loading raw JSON...")
    with open(INPUT_JSON, "r", encoding="utf-8") as f:
        data = json.load(f)

    print(f"Loaded {len(data)} entries. Cleaning...")
    cleaned = clean_and_structure(data)

    # Sort by category then title
    cleaned.sort(key=lambda x: (x["category"], x["title"]))

    # Save
    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(cleaned, f, ensure_ascii=False, indent=2)

    print_summary(data, cleaned)
    print(f"\nCleaned JSON saved to: {OUTPUT_JSON}")


if __name__ == "__main__":
    main()
