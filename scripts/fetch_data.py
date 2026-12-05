"""Download both datasets from the official UCI repository and verify pinned hashes.

Usage: python scripts/fetch_data.py [--force]
"""
import argparse
import json
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ceng463 import config as C  # noqa: E402
from ceng463.data import sha256_file  # noqa: E402

UA = {"User-Agent": "ceng463-takehome-fetch/1.0"}


def download(url: str, dest: Path) -> None:
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=60) as r, open(dest, "wb") as f:
        f.write(r.read())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="re-download even if files exist")
    args = ap.parse_args()
    C.RAW_DIR.mkdir(parents=True, exist_ok=True)

    record = {}
    for name, src in C.SOURCES.items():
        zpath = C.RAW_DIR / src["zip_name"]
        if args.force or not zpath.exists():
            print(f"[{name}] downloading {src['zip_url']}")
            download(src["zip_url"], zpath)
        digest = sha256_file(zpath)
        if digest != src["zip_sha256"]:
            print(f"[{name}] ERROR sha256 mismatch: got {digest}, pinned {src['zip_sha256']}")
            return 1
        print(f"[{name}] OK {zpath.name} sha256={digest}")

        mpath = C.RAW_DIR / src["meta_name"]
        if args.force or not mpath.exists():
            print(f"[{name}] downloading metadata {src['meta_url']}")
            download(src["meta_url"], mpath)
        json.load(open(mpath, encoding="utf-8"))  # must parse
        record[name] = {
            "doi": src["doi"], "zip_url": src["zip_url"], "zip_file": zpath.name,
            "zip_sha256": digest, "metadata_url": src["meta_url"],
            "metadata_file": mpath.name, "metadata_sha256": sha256_file(mpath),
            "license": src["license"],
        }
    with open(C.RAW_DIR / "SOURCES.json", "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2)
    print(f"wrote {C.RAW_DIR / 'SOURCES.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
