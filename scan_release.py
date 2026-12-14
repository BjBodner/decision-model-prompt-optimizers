"""Hygiene scan of this repository before release. Exit code 1 on any hit.

Looks in every text file, and in the string fields of every .npz file, for: absolute paths (drive letters, home
folders, cloud-sync folders), API keys and tokens, session ids, e-mail addresses, and names that must not appear in
the release. Also flags secrets files (.env, *.key), Python caches and items.local.json files.

  python scan_release.py [root]
"""
import re
import sys
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parent)
SELF = Path(__file__).resolve()

PATTERNS = {
    "windows path": r"(?i)\b[a-z]:[\\/]",
    "unix home": r"/(?:Users|home)/[A-Za-z]",
    "cloud folder": r"(?i)onedrive|[\\/]dropbox[\\/]|google ?drive[\\/]",  # "Dropbox" alone is a MetaTool tool
    "temp folder": r"(?i)appdata[\\/]|scratchpad",
    "user name": r"(?i)\bbenjy\b|users[\\/]user\b",
    "openrouter key": r"sk-or-v1-[0-9a-f]{8,}",
    "anthropic key": r"sk-ant-[A-Za-z0-9_-]{8,}",
    "openai key": r"\bsk-[A-Za-z0-9]{20,}",
    "google key": r"AIza[0-9A-Za-z_-]{20,}",
    "perplexity key": r"pplx-[A-Za-z0-9]{20,}",
    "hf token": r"\bhf_[A-Za-z0-9]{20,}",
    "github token": r"\bgh[pousr]_[A-Za-z0-9]{20,}",
    "bearer token": r"(?i)bearer\s+[A-Za-z0-9._-]{16,}",
    "session id": r"(?i)session[_-]?id\"?\s*[:=]\s*\"?[0-9a-f-]{8,}",
    "uuid": r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b",
    "e-mail": r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}",
    "excluded study": r"(?i)pairfix|hubness|hub-options|agent_v3|\bv3[0-9]\b|v3\.[0-9]|fromv3|v32start|ours_files|_fromv",
}
RX = {k: re.compile(v) for k, v in PATTERNS.items()}
TEXT = {".py", ".md", ".txt", ".json", ".jsonl", ".yaml", ".yml", ".svg", ".toml", ".cfg", ".ini", ".csv", ""}
BAD_FILES = re.compile(r"(?i)(^\.env$|\.env$|\.key$|\.pyc$|^items\.local\.json$)")


def scan_text(rel, text, hits):
    for ln, line in enumerate(text.splitlines(), 1):
        for k, rx in RX.items():
            m = rx.search(line)
            if m:
                hits.append(f"{rel}:{ln}: {k}: {m.group(0)[:60]}")


def npz_strings(p):
    out = []
    with np.load(p, allow_pickle=False) as z:
        for k in z.files:
            a = z[k]
            if a.dtype.kind in "US":
                out += [f"{k}={x}" for x in np.ravel(a).tolist()]
    return out


def main():
    hits, n = [], 0
    for p in sorted(ROOT.rglob("*")):
        rel = p.relative_to(ROOT).as_posix()
        if p.is_dir():
            if p.name in ("__pycache__", ".pytest_cache") or (p.parent == ROOT and p.name in ("runs", "cache")):
                hits.append(f"{rel}/: directory must not be released")
            continue
        if p.resolve() == SELF:
            continue
        n += 1
        if BAD_FILES.search(p.name):
            hits.append(f"{rel}: file must not be released")
        if p.suffix == ".npz":
            if not zipfile.is_zipfile(p):
                hits.append(f"{rel}: not a valid npz")
                continue
            scan_text(rel, "\n".join(npz_strings(p)), hits)
        elif p.suffix.lower() in TEXT:
            try:
                scan_text(rel, p.read_text(encoding="utf-8"), hits)
            except UnicodeDecodeError:
                hits.append(f"{rel}: not UTF-8 text")
        scan_text(rel, rel, hits)  # the path itself
    for h in hits:
        print(h)
    print(f"scanned {n} files under {ROOT.name}/: {len(hits)} hits")
    sys.exit(1 if hits else 0)


if __name__ == "__main__":
    main()
