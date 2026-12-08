"""Fetch the introduction of an English Wikipedia article."""

import sys

import requests

API_URL = "https://en.wikipedia.org/w/api.php"
HEADERS = {"User-Agent": "BigDataCamp2026/0.1 (educational script)"}


def fetch_intro(title: str, timeout: float = 10.0) -> str:
    """Return the plain-text introduction of a Wikipedia article."""
    params = {
        "action": "query",
        "format": "json",
        "prop": "extracts",
        "exintro": 1,
        "explaintext": 1,
        "redirects": 1,
        "titles": title,
    }
    resp = requests.get(API_URL, params=params, headers=HEADERS, timeout=timeout)
    resp.raise_for_status()
    page = next(iter(resp.json()["query"]["pages"].values()))
    return page.get("extract", "")


def first_paragraph(title: str) -> str:
    """Return the first non-empty paragraph of a Wikipedia article."""
    intro = fetch_intro(title)
    return next((p.strip() for p in intro.split("\n") if p.strip()), "")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    print(first_paragraph(" ".join(sys.argv[1:]) or "Arenal Volcano"))
