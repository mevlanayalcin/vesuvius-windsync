"""Download public PHercParis4 winding_inference shards & annotations with SHA256-verified shard arrays."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import urllib.parse
import urllib.request

BASE = "https://dl.ash2txt.org/datasets/spiral_datasets/PHercParis4"
HEADERS = {"User-Agent": "Mozilla/5.0"}


def _sanitize_leaf_name(raw_href: str, *, required_suffix: str | None = None) -> str:
    decoded = urllib.parse.unquote(raw_href).strip()
    if not decoded or "/" in decoded or "\\" in decoded or ".." in decoded:
        raise ValueError(f"Unsafe or non-leaf filename rejected: {raw_href!r}")
    name = Path(decoded).name
    if name != decoded or name in (".", ".."):
        raise ValueError(f"Invalid filename rejected: {raw_href!r}")
    if required_suffix and not name.endswith(required_suffix):
        raise ValueError(f"Unexpected suffix for {name!r}")
    return name


def _dl(item: tuple[str, Path]) -> tuple[Path, int]:
    url, dst = item
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 0:
        return dst, dst.stat().st_size
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=60) as r:
        data = r.read()
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(dst)
    return dst, len(data)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="Destination PHercParis4 directory.")
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    root = Path(args.out).resolve()

    top = [
        "umbilicus.json",
        "relative_windings.json",
        "same_windings.json",
        "abs_winding.json",
        "winding_inference/manifest.json",
        "winding_inference/mask_report.json",
        "winding_inference/verification.json",
    ]
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        list(ex.map(_dl, [(f"{BASE}/{rel}", root / rel) for rel in top]))

    manifest = json.loads((root / "winding_inference/manifest.json").read_text())
    tasks, expected = [], {}
    for sh in manifest["shards"]:
        sn = _sanitize_leaf_name(sh["name"])
        tasks.append((f"{BASE}/winding_inference/{urllib.parse.quote(sn)}/manifest.json", root / "winding_inference" / sn / "manifest.json"))
        for desc in sh["arrays"].values():
            fn = _sanitize_leaf_name(desc["file"])
            p = root / "winding_inference" / sn / fn
            tasks.append((f"{BASE}/winding_inference/{urllib.parse.quote(sn)}/{urllib.parse.quote(fn)}", p))
            expected[p] = desc["sha256"]

    req = urllib.request.Request(f"{BASE}/eval_fibers/", headers=HEADERS)
    with urllib.request.urlopen(req, timeout=20) as resp:
        html = resp.read().decode("utf-8", "replace")
    fibers_dir = (root / "eval_fibers").resolve()
    fiber_count = 0
    for raw_href in re.findall(r'href="([^"]+\.json)"', html):
        fn = _sanitize_leaf_name(raw_href, required_suffix=".json")
        dst = (fibers_dir / fn).resolve()
        if dst.parent != fibers_dir:
            raise ValueError(f"Path traversal blocked for {raw_href!r}")
        tasks.append((f"{BASE}/eval_fibers/{urllib.parse.quote(fn)}", dst))
        fiber_count += 1

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        list(ex.map(_dl, tasks))

    for p, exp in expected.items():
        got = hashlib.sha256(p.read_bytes()).hexdigest()
        if got != exp:
            raise RuntimeError(f"SHA256 mismatch on {p}: got {got}, expected {exp}")
    print(f"Downloaded {fiber_count} eval_fibers files and verified {len(expected)} shard arrays to {root}")


if __name__ == "__main__":
    main()
