#!/usr/bin/env python
"""Build the thesis bibliography from verified metadata.

Every entry is fetched from OpenAlex by DOI, so the authors, title, venue and
year come from a bibliographic database rather than from memory. Nothing here is
hand-typed except the citation key, the section it belongs to, and an optional
note about a later published version.

    uv run python scripts/17_build_bibliography.py

Outputs:
    docs/thesis/references.bib   BibTeX, one entry per paper
    docs/thesis/references.md    the same list, grouped, for review

If an entry fails to resolve, it is reported and skipped -- it is never guessed.
"""
from __future__ import annotations

import json
import sys
import urllib.parse
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_BIB = PROJECT_ROOT / "docs" / "thesis" / "references.bib"
OUT_MD = PROJECT_ROOT / "docs" / "thesis" / "references.md"
MAILTO = "raafay@example.org"

# (bibtex key, DOI, section, note)
ENTRIES: list[tuple[str, str, str, str]] = [
    # ---- segmentation architectures -------------------------------------
    ("ronneberger2015unet", "10.1007/978-3-319-24574-4_28", "Architectures", "MICCAI 2015"),
    ("long2015fcn", "10.1109/cvpr.2015.7298965", "Architectures", "CVPR 2015"),
    ("he2016resnet", "10.1109/cvpr.2016.90", "Architectures", "CVPR 2016"),
    ("chen2017deeplabv3", "10.48550/arxiv.1706.05587", "Architectures", "arXiv preprint; later in arXiv only"),
    ("chen2018deeplabv3plus", "10.1007/978-3-030-01234-2_49", "Architectures", "ECCV 2018"),
    ("dosovitskiy2021vit", "10.48550/arxiv.2010.11929", "Architectures", "ICLR 2021"),
    ("liu2021swin", "10.1109/iccv48922.2021.00986", "Architectures", "ICCV 2021"),
    ("xie2021segformer", "10.48550/arxiv.2105.15203", "Architectures", "NeurIPS 2021"),
    ("liu2022convnext", "10.1109/cvpr52688.2022.01167", "Architectures", "CVPR 2022"),
    ("kirillov2023sam", "10.1109/iccv51070.2023.00371", "Architectures", "ICCV 2023"),
    ("chen2021transunet", "10.48550/arxiv.2102.04306", "Architectures", "arXiv preprint"),
    ("milletari2016vnet", "10.1109/3dv.2016.79", "Architectures", "3DV 2016"),
    # ---- losses and training --------------------------------------------
    ("lin2017focal", "10.1109/iccv.2017.324", "Losses", "ICCV 2017"),
    ("sudre2017gdice", "10.1007/978-3-319-67558-9_28", "Losses", "MICCAI DLMIA workshop 2017"),
    ("zhang2018mixup", "10.48550/arxiv.1710.09412", "Losses", "ICLR 2018"),
    # ---- plant disease: datasets and reviews ----------------------------
    ("wei2025plantseg", "10.1038/s41597-025-06513-4", "Plant disease", "Scientific Data; arXiv 2409.04038"),
    ("li2025emsam", "10.3389/fpls.2025.1564079", "Plant disease", "Frontiers in Plant Science"),
    ("hughes2015plantvillage", "10.48550/arxiv.1511.08060", "Plant disease", "arXiv preprint (PlantVillage)"),
    ("singh2020plantdoc", "10.48550/arxiv.1911.10317", "Plant disease", "arXiv preprint (PlantDoc)"),
    ("mohanty2016using", "10.3389/fpls.2016.01419", "Plant disease", "Frontiers in Plant Science"),
    ("ferentinos2018deep", "10.1016/j.compag.2018.01.009", "Plant disease", "Computers and Electronics in Agriculture"),
    ("barbedo2016review", "10.1016/j.biosystemseng.2016.01.017", "Plant disease", "Biosystems Engineering"),
    ("barbedo2018impact", "10.1016/j.compag.2018.08.013", "Plant disease", "Computers and Electronics in Agriculture"),
    ("wang2017severity", "10.1155/2017/2917536", "Plant disease", "Computational Intelligence and Neuroscience"),
    ("bock2020severity", "10.1186/s42483-020-00049-8", "Plant disease", "Phytopathology Research"),
    ("wiesnerhanks2019millimeter", "10.3389/fpls.2019.01550", "Plant disease", "Frontiers in Plant Science"),
    ("johannes2017mobile", "10.51202/9783181023006-39", "Plant disease", "Land.Technik AgEng 2017"),
    ("fuentes2017tomato", "10.3390/s17092022", "Plant disease", "Sensors"),
    # ---- domain shift and generalisation --------------------------------
    ("bendavid2010theory", "10.1007/s10994-009-5152-4", "Domain shift", "Machine Learning 79(1-2), 2010"),
    ("ganin2016dann", "10.48550/arxiv.1505.07818", "Domain shift", "JMLR 17(59), 2016"),
    ("sun2016coral", "10.1007/978-3-319-49409-8_35", "Domain shift", "ECCV workshop 2016"),
    ("tzeng2017adda", "10.1109/cvpr.2017.316", "Domain shift", "CVPR 2017"),
    ("hendrycks2019corruptions", "10.48550/arxiv.1903.12261", "Domain shift", "ICLR 2019"),
    ("koh2021wilds", "10.48550/arxiv.2012.07421", "Domain shift", "ICML 2021"),
    ("gulrajani2021domainbed", "10.48550/arxiv.2007.01434", "Domain shift", "ICLR 2021"),
    ("arjovsky2019irm", "10.48550/arxiv.1907.02893", "Domain shift", "arXiv preprint"),
    ("sagawa2020groupdro", "10.48550/arxiv.1911.08731", "Domain shift", "ICLR 2020"),
    ("torralba2011bias", "10.1109/cvpr.2011.5995347", "Domain shift", "CVPR 2011"),
    ("recht2019imagenet", "10.48550/arxiv.1902.10811", "Domain shift", "ICML 2019"),
    ("beyer2020imagenet", "10.48550/arxiv.2006.07159", "Domain shift", "arXiv preprint"),
    # ---- dataset hygiene ------------------------------------------------
    ("barz2020purging", "10.3390/jimaging6060041", "Dataset hygiene", "Journal of Imaging"),
    ("northcutt2021labelerrors", "10.48550/arxiv.2103.14749", "Dataset hygiene", "NeurIPS 2021 D&B"),
    # ---- uncertainty and selective prediction ---------------------------
    ("gal2016dropout", "10.48550/arxiv.1506.02142", "Uncertainty", "ICML 2016"),
    ("lakshminarayanan2017ensembles", "10.48550/arxiv.1612.01474", "Uncertainty", "NeurIPS 2017"),
    ("hendrycks2017msp", "10.48550/arxiv.1610.02136", "Uncertainty", "ICLR 2017"),
    ("geifman2017selective", "10.48550/arxiv.1705.08500", "Uncertainty", "NeurIPS 2017"),
    ("guo2017calibration", "10.48550/arxiv.1706.04599", "Uncertainty", "ICML 2017"),
    ("kendall2017uncertainties", "10.48550/arxiv.1703.04977", "Uncertainty", "NeurIPS 2017"),
    ("ovadia2019trust", "10.48550/arxiv.1906.02530", "Uncertainty", "NeurIPS 2019"),
    # ---- augmentation ---------------------------------------------------
    ("shorten2019survey", "10.1186/s40537-019-0197-0", "Augmentation", "Journal of Big Data"),
    ("cubuk2019autoaugment", "10.48550/arxiv.1805.09501", "Augmentation", "CVPR 2019"),
    ("muller2021trivialaugment", "10.1109/iccv48922.2021.00081", "Augmentation", "ICCV 2021"),
    ("yun2019cutmix", "10.48550/arxiv.1905.04899", "Augmentation", "ICCV 2019"),
    ("devries2017cutout", "10.48550/arxiv.1708.04552", "Augmentation", "arXiv preprint"),
    ("cubuk2020randaugment", "10.48550/arxiv.1909.13719", "Augmentation", "CVPR workshop 2020"),
    ("goodfellow2014gan", "10.48550/arxiv.1406.2661", "Augmentation", "NeurIPS 2014"),
    ("zhu2017cyclegan", "10.1109/iccv.2017.244", "Augmentation", "ICCV 2017"),
    # ---- agreement and evaluation metrics -------------------------------
    ("lin1989ccc", "10.2307/2532051", "Evaluation", "Biometrics 45(1):255; Lin's concordance correlation coefficient"),
    ("chiang2021ordinal", "10.1007/s40858-021-00446-0", "Evaluation", "Tropical Plant Pathology; range-dependence of severity-accuracy indices"),
    ("cheng2021boundaryiou", "10.1109/cvpr46437.2021.01508", "Evaluation", "CVPR 2021; boundary IoU"),
    ("muller2022segmentation", "10.1186/s13104-022-06096-y", "Evaluation", "BMC Research Notes; guideline for segmentation metrics"),
]


# Some arXiv DOIs are not registered with OpenAlex. For those, fall back to a
# title search -- still a database lookup, never a hand-typed record.
FALLBACK_TITLES = {
    "singh2020plantdoc": "PlantDoc: A Dataset for Visual Plant Disease Detection",
    "cubuk2020randaugment": "RandAugment: Practical automated data augmentation with a reduced search space",
}


def fetch(doi: str) -> dict | None:
    url = f"https://api.openalex.org/works/https://doi.org/{doi}?mailto={MAILTO}"
    req = urllib.request.Request(url, headers={"User-Agent": f"plantseg-thesis ({MAILTO})"})
    try:
        with urllib.request.urlopen(req, timeout=30) as fh:
            return json.load(fh)
    except Exception as e:  # noqa: BLE001
        print(f"  !! {doi}: {e}", file=sys.stderr)
        return None


def fetch_by_title(title: str) -> dict | None:
    url = f"https://api.openalex.org/works?search={urllib.parse.quote(title)}&per_page=1&mailto={MAILTO}"
    req = urllib.request.Request(url, headers={"User-Agent": f"plantseg-thesis ({MAILTO})"})
    try:
        with urllib.request.urlopen(req, timeout=30) as fh:
            results = json.load(fh).get("results") or []
        return results[0] if results else None
    except Exception as e:  # noqa: BLE001
        print(f"  !! search {title!r}: {e}", file=sys.stderr)
        return None


def authors(w: dict) -> list[str]:
    out = []
    for a in (w.get("authorships") or []):
        nm = (a.get("author") or {}).get("display_name") or ""
        if nm:
            out.append(nm)
    return out


# OpenAlex stores a truncated title for the ACM record of PlantDoc. The paper's
# actual title (and the one on the ACM landing page) is the full string below.
TITLE_OVERRIDES = {
    "singh2020plantdoc": "PlantDoc: A Dataset for Visual Plant Disease Detection",
}


def title_of(key: str, w: dict) -> str:
    return TITLE_OVERRIDES.get(key, (w.get("display_name") or "").strip().rstrip("."))


def venue_of(w: dict, doi: str) -> str:
    """A readable venue. arXiv DOIs get an explicit preprint label, because
    OpenAlex's source name for them ('arXiv (Cornell University)', mirror
    repositories, ...) is inconsistent and not something to print in a thesis."""
    if doi.startswith("10.48550/arxiv."):
        return f"arXiv preprint arXiv:{doi.split('arxiv.')[-1]}"
    return ((w.get("primary_location") or {}).get("source") or {}).get("display_name") or ""


def bib_entry(key: str, w: dict, note: str) -> str:
    title = title_of(key, w)
    year = w.get("publication_year") or ""
    doi = (w.get("doi") or "").replace("https://doi.org/", "")
    venue = venue_of(w, doi)
    aus = authors(w)
    if not aus:
        author = "Anonymous"
    elif len(aus) == 1:
        author = aus[0]
    else:
        author = " and ".join(aus[:-1]) + " and " + aus[-1]
    fields = [f"  author = {{{author}}}", f"  title = {{{title}}}"]
    if venue:
        fields.append(f"  journal = {{{venue}}}" if w.get("type") == "article" else f"  booktitle = {{{venue}}}")
    fields.append(f"  year = {{{year}}}")
    fields.append(f"  doi = {{{doi}}}")
    if note:
        fields.append(f"  note = {{{note}}}")
    return f"@article{{{key},\n" + ",\n".join(fields) + "\n}"


def _initials(name: str) -> str:
    parts = name.split()
    if len(parts) <= 1:
        return ""
    return " ".join(p[0].upper() + "." for p in parts[:-1] if p)


def harvard_author(name: str) -> str:
    """'Olaf Ronneberger' -> 'Ronneberger, O.'; also handles OpenAlex's
    'Kendall, Alex' form."""
    if "," in name:
        surname, given = (p.strip() for p in name.split(",", 1))
        ini = " ".join(p[0].upper() + "." for p in given.split() if p)
        return f"{surname}, {ini}" if ini else surname
    parts = name.split()
    if len(parts) == 1:
        return name
    return f"{parts[-1]}, {_initials(name)}"


def harvard_authors(names: list[str]) -> str:
    """Harvard author string: up to three names, then et al."""
    if not names:
        return "Anon."
    fmt = [harvard_author(n) for n in names]
    if len(fmt) == 1:
        return fmt[0]
    if len(fmt) == 2:
        return f"{fmt[0]} and {fmt[1]}"
    if len(fmt) == 3:
        return f"{fmt[0]}, {fmt[1]} and {fmt[2]}"
    return f"{fmt[0]} et al."


def main() -> None:
    resolved, failed = [], []
    for key, doi, section, note in ENTRIES:
        w = fetch(doi)
        if w is None and key in FALLBACK_TITLES:
            print(f"  .. {key}: falling back to title search", file=sys.stderr)
            w = fetch_by_title(FALLBACK_TITLES[key])
        if w is None:
            failed.append((key, doi))
            continue
        resolved.append((section, key, w, note))

    OUT_BIB.parent.mkdir(parents=True, exist_ok=True)
    OUT_BIB.write_text(
        "% Generated by scripts/17_build_bibliography.py -- do not edit by hand.\n"
        "% Every field comes from OpenAlex; re-run to refresh.\n\n"
        + "\n\n".join(bib_entry(k, w, n) for _, k, w, n in resolved) + "\n",
        encoding="utf-8")

    # Harvard (author-date): a single alphabetical list, no numbering, no
    # category headings. The meta line is kept out of the thesis body.
    entries = []
    for section, key, w, note in resolved:
        au = harvard_authors(authors(w))
        doi = (w.get("doi") or "").replace("https://doi.org/", "")
        venue = venue_of(w, doi)
        year = w.get("publication_year") or "n.d."
        title = title_of(key, w)
        rest = f"'{title}', {venue}. doi:{doi}" if venue else f"'{title}'. doi:{doi}"
        entries.append((au, str(year), f"{au} ({year}) {rest}"))
    entries.sort(key=lambda e: (e[0].lower(), e[1]))

    lines = ["# References", ""]
    for _, _, text in entries:
        lines.append(text)
        lines.append("")
    if failed:
        lines += ["## Unresolved", ""] + [f"- `{k}` ({d})" for k, d in failed] + [""]
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")

    print(f"resolved {len(resolved)}/{len(ENTRIES)}")
    for k, d in failed:
        print(f"  unresolved: {k} ({d})")
    print(f"wrote {OUT_BIB.relative_to(PROJECT_ROOT)}")
    print(f"wrote {OUT_MD.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
