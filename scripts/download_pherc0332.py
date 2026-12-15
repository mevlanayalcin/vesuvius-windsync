"""Download public PHerc0332 (20251211183505) spiral metadata, evaluation sets, and optional wc21/model inputs."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
import urllib.parse
import urllib.request

BASE_SPIRAL = "https://dl.ash2txt.org/datasets/spiral_datasets/PHerc0332/20251211183505"
BASE_HF_MODEL = "https://huggingface.co/scrollprize/winding_model_9um/resolve/main"
S3_CT_ZARR = "s3://vesuvius-challenge-open-data/PHerc0332/volumes/20251211183505-2.399um-0.2m-78keV-masked.zarr"
HEADERS = {"User-Agent": "Mozilla/5.0"}


def _sanitize_leaf_name(raw_href: str, *, required_suffix: str | None = None) -> str:
    decoded = urllib.parse.unquote(raw_href).strip()
    if decoded.startswith("./"):
        decoded = decoded[2:]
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
    tmp = dst.with_name(dst.name + ".tmp")
    with urllib.request.urlopen(req, timeout=180) as resp, tmp.open("wb") as handle:
        while True:
            chunk = resp.read(8 << 20)
            if not chunk:
                break
            handle.write(chunk)
    tmp.replace(dst)
    return dst, dst.stat().st_size


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Download public PHerc0332 (20251211183505) spiral evaluation and input assets.")
    ap.add_argument("--out", required=True, help="Destination PHerc0332 directory.")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--with-wc21", action="store_true", help="Also download the 19.6 GiB wc21 object store (m1121seam22_wc21.vcobj).")
    ap.add_argument("--with-winding-model", action="store_true", help="Also download scrollprize/winding_model_9um weights from Hugging Face.")
    ap.add_argument("--max-slice-files", type=int, default=None, help="Optional cap on slice_lines JSON files downloaded (useful for smoke tests).")
    args = ap.parse_args(argv)

    root = Path(args.out).resolve()
    tasks: list[tuple[str, Path]] = [
        (f"{BASE_SPIRAL}/umbilicus/umbilicus.json", root / "umbilicus.json"),
        (f"{BASE_SPIRAL}/spiral-scroll.json", root / "spiral-scroll.json"),
        (f"{BASE_SPIRAL}/anchors/anchors_held_records.json", root / "anchors_held_records.json"),
        (f"{BASE_SPIRAL}/anchors/anchors_train_records.json", root / "anchors_train_records.json"),
        (f"{BASE_SPIRAL}/fr20/inputs/overrides_Vb_FR20_s1_25k.json", root / "fr20_overrides_Vb_FR20_s1_25k.json"),
    ]

    slice_url = f"{BASE_SPIRAL}/slice_lines/PHerc0332_vcslices.volpkg.json/"
    html = urllib.request.urlopen(urllib.request.Request(slice_url, headers=HEADERS), timeout=30).read().decode("utf-8", "replace")
    slice_dir = (root / "slice_lines" / "PHerc0332_vcslices.volpkg.json").resolve()
    slice_count = 0
    for raw_href in re.findall(r'href="([^"]+\.json)"', html):
        if args.max_slice_files is not None and slice_count >= args.max_slice_files:
            break
        fn = _sanitize_leaf_name(raw_href, required_suffix=".json")
        dst = (slice_dir / fn).resolve()
        if dst.parent != slice_dir:
            raise ValueError(f"Path traversal blocked for {raw_href!r}")
        tasks.append((f"{slice_url}{urllib.parse.quote(fn)}", dst))
        slice_count += 1

    if args.with_wc21:
        tasks.append((f"{BASE_SPIRAL}/wc21/m1121seam22_wc21.vcobj", root / "m1121seam22_wc21.vcobj"))
    if args.with_winding_model:
        tasks.append((f"{BASE_HF_MODEL}/ckpt_final.pth", root / "models" / "winding_model_9um_ckpt_final.pth"))
        tasks.append((f"{BASE_HF_MODEL}/config.json", root / "models" / "winding_model_9um_config.json"))

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        list(ex.map(_dl, tasks))

    print(f"Downloaded {len(tasks)} public PHerc0332 assets ({slice_count} slice_lines JSONs) to {root}")
    print(f"Public CT OME-Zarr (L2=9.596um): {S3_CT_ZARR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
