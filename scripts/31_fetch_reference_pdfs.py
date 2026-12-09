#!/usr/bin/env python
"""Fetch an open-access PDF for every paper cited in the thesis.

Destination is ``<project root>/Reference Papers/`` -- deliberately *outside*
the repository, so no copyrighted publisher PDF is ever committed. Papers that
are already in the folder are detected by reading the first page of each
existing PDF and matching it against the reference titles, so the script never
downloads the same paper twice.

Resolution order for each reference:
  1. arXiv DOI  -> https://arxiv.org/pdf/<id>
  2. Unpaywall  -> best open-access PDF for the published DOI
  3. arXiv title search -> the arXiv version of a published paper, if one exists
  4. otherwise  -> reported as paywalled, nothing written

Usage:
    uv run --with pypdf python scripts/31_fetch_reference_pdfs.py [--dry-run]
"""
from __future__ import annotations

import argparse
import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REFS = PROJECT_ROOT / "docs" / "thesis" / "references.md"
OUT = PROJECT_ROOT.parent / "Reference Papers"

EMAIL = "abdulraafay.syed@gmail.com"      # required by Unpaywall; the author's own
UA = "Mozilla/5.0 (compatible; thesis-ref-fetch/1.0; +mailto:%s)" % EMAIL
SLEEP = 1.0


def fetch(url: str, binary: bool = False):
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=90) as r:
        data = r.read()
    return data if binary else data.decode("utf-8", "replace")


def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9 ]+", " ", (s or "").lower()).strip()


# PDF text extraction leaves ligatures and typographic punctuation behind;
# "efficient" can come out as "e\ufb01cient" and "U-Net" as "U\u2010Net".
_SUBS = {"\ufb01": "fi", "\ufb02": "fl", "\ufb00": "ff", "\ufb03": "ffi",
         "\ufb04": "ffl", "\u2019": "'", "\u2010": "-", "\u2013": "-", "\u2014": "-"}


def flat(s: str) -> str:
    """Lower-case, ASCII-only, whitespace-collapsed -- for verbatim matching."""
    for k, v in _SUBS.items():
        s = s.replace(k, v)
    s = s.encode("ascii", "ignore").decode()
    return " ".join(re.sub(r"[^a-z0-9]+", " ", s.lower()).split())


def sim(a: str, b: str) -> float:
    A, B = set(norm(a).split()), set(norm(b).split())
    return len(A & B) / max(1, min(len(A), len(B)))


def title_key(title: str) -> str:
    """First 8 words of a title, flattened -- strict enough to be a fingerprint."""
    return " ".join(flat(title).split()[:8])


def parse_refs() -> list[dict]:
    out = []
    for line in REFS.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        m = re.match(r"^(.*?)\s*\((\d{4}[a-z]?)\)\s+'(.*)',\s*(.*?)(?:\.?\s*doi:(\S+))?$", line) or \
            re.match(r"^(.*?)\s*\((\d{4}[a-z]?)\)\s+'(.*)'\.?\s*doi:(\S+)$", line)
        if not m:
            continue
        g = m.groups()
        authors, year, title = g[0].strip(), g[1], g[2]
        doi = (g[-1] or "").rstrip(".")
        surname = re.split(r"[,\s]+", authors)[0]
        multi = " et al." if "et al." in authors else ""
        out.append(dict(surname=surname, multi=multi, year=year, title=title, doi=doi))
    return out


def target_name(r: dict) -> str:
    short = " ".join(re.sub(r"[^A-Za-z0-9 \-]+", "", r["title"]).split()[:7])
    return f"{r['surname']}{r['multi']} ({r['year']}) - {short}.pdf"


def existing_titles() -> list[tuple[str, str]]:
    """(filename, flattened first-page text) for every PDF already in the folder."""
    try:
        from pypdf import PdfReader
    except ImportError:
        print("  [warn] pypdf unavailable -- cannot detect existing papers")
        return []
    found = []
    for p in sorted(OUT.glob("*.pdf")):
        try:
            txt = PdfReader(str(p)).pages[0].extract_text() or ""
        except Exception:
            txt = ""
        found.append((p.name, flat(txt)))
    return found


def already_have(ref: dict, pages: list[tuple[str, str]]) -> str | None:
    """Return the filename already holding this paper, if any.

    A verbatim containment test on the flattened title, not a word-overlap
    score: overlap counts "plant", "disease" and "images" as agreement and
    matches almost anything against a page that carries an abstract.
    """
    key = title_key(ref["title"])
    if len(key) < 8:
        return None
    return next((f for f, txt in pages if key in txt), None)


def arxiv_id_from_doi(doi: str) -> str | None:
    m = re.match(r"10\.48550/arxiv\.(.+)$", doi, re.I)
    return m.group(1) if m else None


def unpaywall_pdf(doi: str) -> str | None:
    try:
        j = json.loads(fetch(f"https://api.unpaywall.org/v2/{urllib.parse.quote(doi)}?email={EMAIL}"))
    except Exception:
        return None
    best = j.get("best_oa_location") or {}
    return best.get("url_for_pdf") or best.get("url")


def arxiv_by_title(title: str) -> str | None:
    q = urllib.parse.quote(f'ti:"{title}"')
    try:
        xml = fetch(f"https://export.arxiv.org/api/query?search_query={q}&max_results=3")
    except Exception:
        return None
    for entry in xml.split("<entry>")[1:]:
        t = (re.search(r"<title>([\s\S]*?)</title>", entry) or [None, ""])[1]
        if sim(title, t) >= 0.8:
            return (re.search(r"<id>http://arxiv.org/abs/([^<]+)</id>", entry) or [None, None])[1]
    return None


def download(url: str, dest: Path) -> bool:
    try:
        blob = fetch(url, binary=True)
    except Exception as e:
        print(f"      download failed: {str(e)[:70]}")
        return False
    if not blob.startswith(b"%PDF"):
        print("      not a PDF (publisher landing page?)")
        return False
    dest.write_bytes(blob)
    return True


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    OUT.mkdir(exist_ok=True)
    refs = parse_refs()
    have = existing_titles()
    print(f"{len(refs)} references; {len(have)} PDFs already in {OUT.name}/\n")

    skipped, got, walled, failed = [], [], [], []
    for r in refs:
        name = target_name(r)
        # already on disk, either under our name or under an earlier filename
        if (OUT / name).exists():
            skipped.append((r, "same filename"))
            print(f"  SKIP  {name}")
            continue
        hit = already_have(r, have)
        if hit:
            skipped.append((r, f"already present as {hit}"))
            print(f"  SKIP  {r['surname']} {r['year']}  (already present as {hit})")
            continue

        print(f"  GET   {name}")
        if args.dry_run:
            got.append((r, "dry-run"))
            continue

        url = None
        aid = arxiv_id_from_doi(r["doi"])
        if aid:
            url = f"https://arxiv.org/pdf/{aid}"
        elif r["doi"]:
            url = unpaywall_pdf(r["doi"])
            time.sleep(SLEEP)

        if url and download(url, OUT / name):
            got.append((r, url))
        else:
            aid2 = arxiv_by_title(r["title"])
            time.sleep(SLEEP)
            if aid2 and download(f"https://arxiv.org/pdf/{aid2}", OUT / name):
                got.append((r, f"arXiv {aid2}"))
            elif url:
                failed.append((r, url))
            else:
                walled.append((r, "no open-access copy"))
        time.sleep(SLEEP)

    print(f"\n=== summary ===")
    print(f"  downloaded : {len(got)}")
    print(f"  already had: {len(skipped)}")
    print(f"  paywalled  : {len(walled)}")
    print(f"  failed     : {len(failed)}")
    for r, why in walled:
        print(f"    paywalled: {r['surname']} {r['year']} -- {r['title'][:55]}")
    for r, why in failed:
        print(f"    failed   : {r['surname']} {r['year']} -- {why[:70]}")


if __name__ == "__main__":
    main()
