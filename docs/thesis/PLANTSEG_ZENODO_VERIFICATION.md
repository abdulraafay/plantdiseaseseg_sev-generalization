# PlantSeg v7 verification — Zenodo release vs local copy

Date: 10 December 2026

**Zenodo DOI:** 10.5281/zenodo.17719108
**Record:** 17719108

## Published file

| Field | Value |
|---|---|
| File | `plantseg.zip` |
| Size | 1,057,281,724 bytes |
| MD5 | `9358a66dff88cdd15c4fe009763c40a3` |

## Local copies compared

- `Code/plantseg`
- `data/plantseg`

## Result

Both local copies are byte-identical to the extracted Zenodo release at file level.

- Files compared: **15,552** (excluding `.DS_Store`)
- File-list differences: **0**
- Per-file MD5 differences: **0**
- Folder fingerprint (MD5 of the sorted `md5 -r` manifest): **`913fce2b6864217df98ab466e05b7d21`** for the Zenodo extract, `Code/plantseg` and `data/plantseg`

`Code/plantseg` contains two additional `.DS_Store` metadata files. They are not part of the dataset and were excluded from the comparison.

## Reproduction

```bash
curl -L -o plantseg.zip \
  "https://zenodo.org/api/records/17719108/files/plantseg.zip/content"
md5 plantseg.zip
# 9358a66dff88cdd15c4fe009763c40a3

unzip -q plantseg.zip
cd plantseg
find . -type f ! -name '.DS_Store' -print0 \
  | sort -z \
  | xargs -0 md5 -r \
  | md5
# 913fce2b6864217df98ab466e05b7d21
```

On Linux, replace `md5 -r` with `md5sum` and `md5` with `md5sum`.
