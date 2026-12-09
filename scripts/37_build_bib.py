#!/usr/bin/env python
"""Build docs/thesis/references.bib from the thesis reference list.

Metadata is taken from Crossref where available and from the arXiv API for
arXiv DOIs.  The year is always the year used in the thesis, so the BibTeX
keys and the in-text citations agree.
"""
from __future__ import annotations

import json
import re
import time
import unicodedata
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REFS = ROOT / "docs" / "thesis" / "references.md"
OUT = ROOT / "docs" / "thesis" / "references.bib"
UA = "MScThesisBib/1.0 (mailto:thesis@example.org)"


def get_json(url: str, tries: int = 3) -> dict:
    last = None
    for _ in range(tries):
        try:
            req = urllib.request.Request(
                url, headers={"User-Agent": UA, "Accept": "application/json"}
            )
            with urllib.request.urlopen(req, timeout=40) as r:
                return json.load(r)
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(1.5)
    raise last  # type: ignore[misc]


def get_bytes(url: str, tries: int = 3) -> bytes:
    last = None
    for _ in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=40) as r:
                return r.read()
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(1.5)
    raise last  # type: ignore[misc]


def clean(text: str) -> str:
    text = re.sub(r"<[^>]+>", "", text or "")
    text = text.replace("&", r"\&").replace("%", r"\%").replace("#", r"\#")
    return re.sub(r"\s+", " ", text).strip()


def bibkey(surname: str, year: str, used: set[str]) -> str:
    base = unicodedata.normalize("NFKD", surname)
    base = "".join(c for c in base if not unicodedata.combining(c))
    base = re.sub(r"[^A-Za-z]", "", base).lower() or "ref"
    key = f"{base}{year}"
    if key not in used:
        used.add(key)
        return key
    for ch in "abcdefghijklmnopqrstuvwxyz":
        candidate = f"{base}{year}{ch}"
        if candidate not in used:
            used.add(candidate)
            return candidate
    n = 2
    while f"{base}{year}{n}" in used:
        n += 1
    candidate = f"{base}{year}{n}"
    used.add(candidate)
    return candidate


def parse_references() -> list[dict[str, str]]:
    refs = []
    for line in REFS.read_text(encoding="utf-8").splitlines():
        if not re.match(r"^[A-Z]", line):
            continue
        m = re.match(r"^([A-Z][^,]+),\s.*?\((\d{4})\)\s*'([^']+)'", line)
        doi = re.search(r"doi:\s*(\S+)", line)
        if m and doi:
            refs.append(
                {
                    "surname": m.group(1).strip(),
                    "year": m.group(2),
                    "title_fallback": m.group(3).strip(),
                    "doi": doi.group(1).rstrip(".").strip(),
                }
            )
    return refs


def fetch_arxiv(ids: list[str]) -> dict[str, dict]:
    """Use OpenAlex, which indexes arXiv DOIs; the arXiv API rate-limits."""
    out: dict[str, dict] = {}
    for aid in ids:
        try:
            d = get_json("https://api.openalex.org/works/https://doi.org/10.48550/arxiv." + aid)
        except Exception:  # noqa: BLE001
            continue
        authors = []
        for a in d.get("authorships", []):
            name = (a.get("author") or {}).get("display_name") or ""
            if not name:
                continue
            parts = name.rsplit(" ", 1)
            authors.append(f"{parts[1]}, {parts[0]}" if len(parts) == 2 else name)
        out[aid] = {
            "title": d.get("title") or "",
            "authors": authors,
            "primary": "",
        }
        time.sleep(0.2)
    return out


def main() -> None:
    refs = parse_references()
    arxiv_ids = [
        m.group(1)
        for r in refs
        if (m := re.match(r"10\.48550/arxiv\.(.+)$", r["doi"], re.I))
    ]
    arxiv = fetch_arxiv(arxiv_ids)

    entries: list[str] = []
    used: set[str] = set()
    failures: list[tuple[str, str, str, str]] = []
    year_mismatch: list[tuple[str, str, str]] = []

    for r in refs:
        arxiv_match = re.match(r"10\.48550/arxiv\.(.+)$", r["doi"], re.I)
        fields: list[tuple[str, str]]
        entry_type = "misc"

        if arxiv_match:
            aid = re.sub(r"v\d+$", "", arxiv_match.group(1))
            meta = arxiv.get(aid)
            if not meta:
                meta = {"title": r["title_fallback"], "authors": [r["surname"]], "primary": ""}
            fields = [
                ("author", " and ".join(meta["authors"])),
                ("title", "{" + clean(meta["title"]) + "}"),
                ("year", r["year"]),
                ("eprint", aid),
                ("archivePrefix", "arXiv"),
            ]
            if meta.get("primary"):
                fields.append(("primaryClass", meta["primary"]))
            fields += [
                ("howpublished", "arXiv preprint arXiv:" + aid),
                ("doi", r["doi"]),
            ]
        else:
            try:
                msg = get_json(
                    "https://api.crossref.org/works/" + urllib.parse.quote(r["doi"])
                )["message"]
            except Exception as exc:  # noqa: BLE001
                failures.append((r["surname"], r["year"], r["doi"], str(exc)))
                continue

            authors = []
            for a in msg.get("author", []):
                fam = a.get("family") or a.get("name") or ""
                giv = a.get("given") or ""
                if fam:
                    authors.append(f"{fam}, {giv}".strip().rstrip(","))
            author_field = " and ".join(authors) if authors else r["surname"]

            title = (msg.get("title") or [r["title_fallback"]])[0]
            container = (msg.get("container-title") or [""])[0]
            typ = msg.get("type", "")
            entry_type = (
                "article"
                if typ == "journal-article"
                else "inproceedings"
                if typ == "proceedings-article"
                else "incollection"
                if typ == "book-chapter"
                else "misc"
            )
            fields = [
                ("author", author_field),
                ("title", "{" + clean(title) + "}"),
                ("year", r["year"]),
            ]
            if container and entry_type != "misc":
                fields.append(
                    ("journal" if entry_type == "article" else "booktitle", clean(container))
                )
            if msg.get("volume"):
                fields.append(("volume", str(msg["volume"])))
            if msg.get("issue"):
                fields.append(("number", str(msg["issue"])))
            if msg.get("page"):
                fields.append(("pages", str(msg["page"]).replace("-", "--")))
            if msg.get("publisher"):
                fields.append(("publisher", clean(msg["publisher"])))
            fields.append(("doi", r["doi"]))

            for key in ("published-print", "published-online", "issued", "created"):
                parts = msg.get(key, {}).get("date-parts")
                if parts and str(parts[0][0]) != r["year"]:
                    year_mismatch.append((r["surname"], r["year"], str(parts[0][0])))
                    break

        key = bibkey(r["surname"], r["year"], used)
        body = ",\n".join(f"  {k} = {{{v}}}" for k, v in fields)
        entries.append(f"@{entry_type}{{{key},\n{body}\n}}")

    OUT.write_text("\n\n".join(entries) + "\n", encoding="utf-8")
    print(f"wrote {OUT} with {len(entries)} of {len(refs)} entries")
    if failures:
        print("failures:")
        for f in failures:
            print("  ", f)
    if year_mismatch:
        print("different official year (thesis year kept):")
        for y in year_mismatch:
            print("  ", y)


if __name__ == "__main__":
    main()
