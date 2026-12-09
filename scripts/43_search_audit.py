#!/usr/bin/env python
"""Reproducible literature-search audit for thesis section 2.1.

Runs five OpenAlex title/abstract queries, records the hit counts, pages
through every result, and deduplicates by OpenAlex work ID. Writes a CSV
that can be cited in the thesis table.

OpenAlex is used because it is openly accessible and reproducible; the
thesis text should name it honestly. Scopus/Web of Science exports were not
retained.
"""
from __future__ import annotations

import csv
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts" / "search_audit.csv"
MAIL = "abdulraafay.syed@gmail.com"

QUERIES = {
    "Q1 Segmentation": '("plant disease" OR "plant diseases" OR "leaf disease" OR "crop disease") AND (segmentation OR "semantic segmentation")',
    "Q2 Severity": '("plant disease" OR "leaf disease" OR "crop disease") AND (severity OR "disease severity") AND (image OR vision OR "deep learning")',
    "Q3 Cross-crop/shift": '("cross-crop" OR "cross-species" OR "unseen crop" OR "domain shift" OR "domain generalisation" OR "distribution shift") AND ("plant disease" OR "crop disease" OR "leaf disease")',
    "Q4 Uncertainty/referral": '(uncertainty OR calibration OR "out-of-distribution" OR "selective prediction") AND ("plant disease" OR "crop disease" OR "leaf disease")',
    "Q5 Architectures": '("U-Net" OR "DeepLab" OR "SegFormer" OR "ConvNeXt") AND ("plant disease" OR "leaf disease" OR "crop disease")',
}

BASE = "https://api.openalex.org/works"
FILTER_TAIL = "from_publication_date:2015-01-01,to_publication_date:2026-12-31"


def get_json(url: str, tries: int = 6) -> dict:
    for attempt in range(tries):
        try:
            req = urllib.request.Request(
                url, headers={"User-Agent": f"thesis-search-audit/1.0 (mailto:{MAIL})"}
            )
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.load(r)
        except Exception as exc:  # noqa: BLE001
            wait = 10 * (attempt + 1)
            print(f"  retry {attempt + 1}/{tries} after {wait}s: {exc}")
            time.sleep(wait)
    raise RuntimeError(f"failed: {url}")


def main() -> None:
    rows: list[dict[str, str]] = []
    counts: dict[str, int] = {}

    for name, query in QUERIES.items():
        filter_value = f"title_and_abstract.search:{query},{FILTER_TAIL}"
        cursor = "*"
        seen_for_query = 0
        first = True
        while cursor:
            params = {
                "filter": filter_value,
                "per-page": 200,
                "cursor": cursor,
                "select": "id,doi,title,publication_year",
                "mailto": MAIL,
            }
            data = get_json(BASE + "?" + urllib.parse.urlencode(params))
            if first:
                counts[name] = data["meta"]["count"]
                print(f"{name}: {counts[name]}")
                first = False
            for work in data["results"]:
                rows.append(
                    {
                        "query": name,
                        "openalex_id": work["id"].rsplit("/", 1)[-1],
                        "doi": work.get("doi") or "",
                        "title": (work.get("title") or "").replace("\n", " "),
                        "year": str(work.get("publication_year") or ""),
                    }
                )
                seen_for_query += 1
            cursor = data["meta"].get("next_cursor")
            time.sleep(2)
        print(f"  fetched {seen_for_query}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh, fieldnames=["query", "openalex_id", "doi", "title", "year"]
        )
        writer.writeheader()
        writer.writerows(rows)

    unique = {r["openalex_id"] for r in rows}
    by_doi = {r["doi"].lower() for r in rows if r["doi"]}
    print()
    print("identified (sum of query counts):", sum(counts.values()))
    print("rows fetched:", len(rows))
    print("unique OpenAlex IDs:", len(unique))
    print("unique non-empty DOIs:", len(by_doi))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
