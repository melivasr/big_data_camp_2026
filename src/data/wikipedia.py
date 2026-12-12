"""Fetch the introduction of an English Wikipedia article."""

import sys

import requests

API_URL = "https://en.wikipedia.org/w/api.php"
HEADERS = {"User-Agent": "BigDataCamp2026/0.1 (educational script)"}

# Offline copy for compute nodes without internet. Source: English Wikipedia,
# "Arenal Volcano", first paragraph (CC BY-SA 4.0).
ARENAL_PARAGRAPH = (
    "Arenal Volcano (Spanish: Volcán Arenal) is a recently active andesitic stratovolcano "
    "in north-western Costa Rica around 90 km (56 mi) northwest of San José, in the province "
    "of Alajuela, canton of San Carlos, and district of La Fortuna. The Arenal volcano stands "
    "1,633 metres (5,358 ft) high. It is conically shaped with a crater 140 metres (460 ft) in "
    "diameter. Geologically, Arenal is considered a young volcano and it is estimated to be "
    'less than 7,500 years old. It is also known as "Pan de Azúcar", "Canaste", '
    '"Volcan Costa Rica", "Volcan Río Frío" or "Guatusos Peak".'
)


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


def first_paragraph_or_offline(
    title: str, offline: str = ARENAL_PARAGRAPH
) -> tuple[str, str]:
    """Return ``(paragraph, source)``; use the offline copy if the request fails."""
    try:
        paragraph = first_paragraph(title)
        if paragraph:
            return paragraph, "wikipedia"
    except requests.RequestException as exc:
        print(
            f"No internet access ({type(exc).__name__}); using the offline paragraph."
        )
    return offline, "offline"


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    print(first_paragraph(" ".join(sys.argv[1:]) or "Arenal Volcano"))
