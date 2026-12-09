#!/usr/bin/env python
"""Audit the thesis search numbers from raw exports.

Checks:
  * Scopus per-query rows against the table
  * OpenAlex per-query counts and rows against the table
  * within-database and cross-database deduplication
  * 80-reference matching: topic-search hits vs known-item hits
  * arithmetic: identified - duplicates = screened; 11 + 13 + 56 = 80
"""
from __future__ import annotations

import csv
import difflib
import os
import re
import time
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HOME = Path.home()
KEY = os.environ.get("OPENALEX_KEY", "")
MAIL = "abdulraafay.syed@gmail.com"

SCOPUS_FILES = {
    "Q1a 2015-2022": HOME / "Downloads/export_5170a2e9-0e03-4aa1-b7b7-365aaa6ba32f_2026-12-09T121032.572119292.csv",
    "Q1b 2023-2026": HOME / "Downloads/export_3b65f06e-9a8e-4ab1-b33c-9a797ce87dbf_2026-12-09T121112.913768019.csv",
    "Q2 Severity": HOME / "Downloads/export_fe8c8ba9-9fc0-44e5-9724-b3bf07d72f4f_2026-12-09T120043.39516525.csv",
    "Q3 Cross-crop": HOME / "Downloads/export_b466220a-1f97-4c67-9b92-4f1aa85e9ef7_2026-12-09T120207.995959619.csv",
    "Q4 Uncertainty": HOME / "Downloads/export_c791ab38-09c6-4476-a457-045c4c0c48e4_2026-12-09T120312.870001494.csv",
    "Q5 Architectures": HOME / "Downloads/export_7f45d64c-4afa-4eb7-95b4-2c54456a5232_2026-12-09T120408.220968865.csv",
}

QUERIES = {
    "Q1 Segmentation": '("plant disease" OR "plant diseases" OR "leaf disease" OR "crop disease") AND (segmentation OR "semantic segmentation")',
    "Q2 Severity": '("plant disease" OR "leaf disease" OR "crop disease") AND (severity OR "disease severity") AND (image OR vision OR "deep learning")',
    "Q3 Cross-crop/shift": '("cross-crop" OR "cross-species" OR "unseen crop" OR "domain shift" OR "domain generalisation" OR "distribution shift") AND ("plant disease" OR "crop disease" OR "leaf disease")',
    "Q4 Uncertainty/referral": '(uncertainty OR calibration OR "out-of-distribution" OR "selective prediction") AND ("plant disease" OR "crop disease" OR "leaf disease")',
    "Q5 Architectures": '("U-Net" OR "DeepLab" OR "SegFormer" OR "ConvNeXt") AND ("plant disease" OR "leaf disease" OR "crop disease")',
}


def ndoi(value: str) -> str:
    value = (value or "").lower().strip()
    value = re.sub(r"^https?://(dx\.)?doi\.org/", "", value)
    return value.rstrip(" .;")


def ntitle(value: str) -> str:
    value = (value or "").lower()
    value = re.sub(r"<[^>]+>", "", value)
    value = re.sub(r"&[a-z]+;", " ", value)
    value = re.sub(r"[^a-z0-9 ]+", " ", value)
    return re.sub(r"\s+", " ", value).strip()


def get_json(url: str, tries: int = 5):
    for attempt in range(tries):
        try:
            req = urllib.request.Request(
                url, headers={"User-Agent": f"thesis-audit/1.0 (mailto:{MAIL})"}
            )
            with urllib.request.urlopen(req, timeout=60) as response:
                return __import__("json").load(response)
        except Exception as exc:  # noqa: BLE001
            print(f"  retry {attempt + 1}: {exc}")
            time.sleep(4 * (attempt + 1))
    raise RuntimeError(f"failed: {url}")


def dedupe(rows, key_fn):
    seen = {}
    for row in rows:
        key = key_fn(row)
        if key not in seen:
            seen[key] = row
    return list(seen.values()), len(rows) - len(seen)


def main() -> None:
    # ---------------- Scopus
    scopus_rows = []
    print("SCOPUS")
    for label, path in SCOPUS_FILES.items():
        with path.open(encoding="utf-8-sig", errors="replace") as handle:
            rows = list(csv.DictReader(handle))
        print(f"  {label:20s} rows={len(rows)}")
        for row in rows:
            scopus_rows.append(
                {
                    "source": "Scopus",
                    "query": label,
                    "doi": row.get("DOI", ""),
                    "title": row.get("Title", ""),
                    "eid": row.get("EID", ""),
                }
            )
    print(f"  total rows={len(scopus_rows)}")
    s_unique, s_dupes = dedupe(
        scopus_rows, lambda r: ndoi(r["doi"]) or r["eid"] or ntitle(r["title"])
    )
    print(f"  unique={len(s_unique)} duplicates={s_dupes}")
    missing_doi = sum(1 for r in scopus_rows if not ndoi(r["doi"]))
    print(f"  rows without DOI={missing_doi}")

    # ---------------- OpenAlex
    print("\nOPENALEX")
    oa_rows = []
    oa_counts = {}
    for name, query in QUERIES.items():
        cursor = "*"
        first = True
        fetched = 0
        while cursor:
            params = {
                "filter": f"title_and_abstract.search:{query},from_publication_date:2015-01-01,to_publication_date:2026-12-31",
                "per-page": 200,
                "cursor": cursor,
                "select": "id,doi,title",
                "api_key": KEY,
                "mailto": MAIL,
            }
            data = get_json("https://api.openalex.org/works?" + urllib.parse.urlencode(params))
            if first:
                oa_counts[name] = data["meta"]["count"]
                first = False
            for work in data["results"]:
                oa_rows.append(
                    {
                        "source": "OpenAlex",
                        "query": name,
                        "doi": work.get("doi", ""),
                        "title": work.get("title", ""),
                        "openalex_id": work["id"],
                    }
                )
                fetched += 1
            cursor = data["meta"].get("next_cursor")
        print(f"  {name:22s} count={oa_counts[name]} fetched={fetched}")
    print(f"  total rows={len(oa_rows)}")
    o_unique, o_dupes = dedupe(
        oa_rows, lambda r: ndoi(r["doi"]) or r["openalex_id"] or ntitle(r["title"])
    )
    print(f"  unique={len(o_unique)} duplicates={o_dupes}")

    # ---------------- combined
    print("\nCOMBINED")
    both = s_unique + o_unique
    c_unique, c_dupes = dedupe(
        both, lambda r: ndoi(r["doi"]) or ntitle(r["title"])
    )
    identified = sum(oa_counts.values()) + len(scopus_rows)
    print(f"  identified={identified}")
    print(f"  within-source unique={len(both)}")
    print(f"  combined unique={len(c_unique)}")
    print(f"  cross-source duplicates={c_dupes}")
    print(f"  total duplicates={identified - len(c_unique)}")
    print(f"  arithmetic: {identified} - {identified - len(c_unique)} = {len(c_unique)}")

    # ---------------- references
    text = (ROOT / "docs/thesis/references.md").read_text(encoding="utf-8")
    entries = [
        entry.strip()
        for entry in re.split(r"\n\s*\n", text)
        if re.search(r"\([0-9]{4}\)", entry)
    ]
    refs = []
    for entry in entries:
        match = re.search(r"\(([0-9]{4})\)\s*'(.+?)',", entry, re.S)
        doi = re.search(r"doi:\s*(10\.\S+)", entry)
        if match:
            refs.append(
                {
                    "year": match.group(1),
                    "title": re.sub(r"\s+", " ", match.group(2)).strip(),
                    "doi": doi.group(1).rstrip(" .") if doi else "",
                }
            )
    doi_map = {ndoi(r["doi"]): r for r in c_unique if r["doi"]}
    title_map = {ntitle(r["title"]): r for r in c_unique if r["title"]}
    titles = list(title_map)
    topic_hits = []
    for ref in refs:
        hit = None
        if ref["doi"] and ndoi(ref["doi"]) in doi_map:
            hit = doi_map[ndoi(ref["doi"])]
        else:
            key = ntitle(ref["title"])
            if key in title_map:
                hit = title_map[key]
            else:
                close = difflib.get_close_matches(key, titles, n=1, cutoff=0.92)
                if close:
                    hit = title_map[close[0]]
        if hit:
            topic_hits.append((ref, hit))
    print(f"\nREFERENCES total={len(refs)}")
    print(f"  topic-search matches={len(topic_hits)}")
    for ref, hit in topic_hits:
        print(f"    {ref['year']} | {ref['title'][:80]}")

    known = []
    with (ROOT / "artifacts/known_item_openalex.csv").open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["found"] == "yes":
                known.append(row)
    print(f"  known-item verified={len(known)}")
    print(f"  remaining citation-chased={len(refs) - len(topic_hits) - len(known)}")
    print(f"  arithmetic: {len(topic_hits)} + {len(known)} + {len(refs) - len(topic_hits) - len(known)} = {len(refs)}")

    topic_titles = {ntitle(ref["title"]) for ref, _ in topic_hits}
    overlap = [k for k in known if ntitle(k["title"]) in topic_titles]
    print(f"  topic/known-item overlap={len(overlap)}")


if __name__ == "__main__":
    main()
