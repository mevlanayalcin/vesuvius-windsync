"""Public input discovery and read-only cache loading for the WSM benchmark."""
from __future__ import annotations

import json
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import scipy.ndimage

from vesuvius_windsync.io import load_winding_store
from vesuvius_windsync.wsm_bridge import load_wsm_normals_npz

BASE = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"


def _list_objects(prefix: str, *, delimiter: bool = False):
    """Follow the S3 continuation token even for mesh trees larger than 1000 files."""
    query = {"list-type": "2", "prefix": prefix}
    if delimiter:
        query["delimiter"] = "/"
    path = "{*}CommonPrefixes/{*}Prefix" if delimiter else "{*}Contents/{*}Key"
    while True:
        with urllib.request.urlopen(BASE + "?" + urllib.parse.urlencode(query), timeout=60) as response:
            root = ET.parse(response).getroot()
        for node in root.findall(path):
            if node.text:
                yield node.text
        token = root.findtext("{*}NextContinuationToken")
        if not token:
            return
        query["continuation-token"] = token


def _download(path: str, dst: Path) -> None:
    if not dst.exists():
        tmp = dst.with_suffix(dst.suffix + ".part")
        urllib.request.urlretrieve(BASE + urllib.parse.quote(path), tmp)
        tmp.replace(dst)


def load_segments(scroll: str, src: Path, roi: tuple[int, ...], *, offline: bool = False):
    """Apply the published reference filters to the downloaded or local .tifxyz grids."""
    import tifffile

    if offline:
        folders = sorted(d for d in src.iterdir() if d.is_dir() and not d.name.startswith("."))
    else:
        folders = []
        for pref in sorted(_list_objects(f"{scroll}/segments/", delimiter=True)):
            metas = [
                key for key in _list_objects(pref + "mesh/")
                if key.endswith(".tifxyz/meta.json")
                and (scroll != "PHerc0139" or ("20250728140407" in key and "/intermediate/" not in key))
            ]
            if not metas:
                continue
            folder = src / Path(pref).name
            folder.mkdir(parents=True, exist_ok=True)
            mesh = min(metas).removesuffix("meta.json")
            for fn in ("meta.json", "x.tif", "y.tif", "z.tif"):
                _download(mesh + fn, folder / fn)
            folders.append(folder)

    segs = []
    for folder in folders:
        grid = np.stack([tifffile.imread(folder / f"{a}.tif") for a in "zyx"], axis=-1).astype(np.float64)
        valid = np.all(np.isfinite(grid) & (grid >= 0), axis=-1)
        for axis in range(3 if scroll == "PHerc0139" else 1):
            values = grid[..., axis]
            valid &= (values >= roi[2 * axis] + 32) & (values <= roi[2 * axis + 1] - 32)
        if int(valid.sum()) >= (40 if scroll == "PHerc0139" else 20):
            segs.append((folder.name, grid, valid))
    if not segs:
        raise ValueError(f"No usable {scroll} reference segments in {src}")
    return segs


def download_umbilicus(scroll: str, dst: Path) -> Path:
    if dst.exists():
        return dst
    if scroll == "PHerc0800":
        _download("PHerc0800/representations/umbilicus/20250521135224-umbilicus-20260924033751.json", dst)
        return dst

    def _read(path):
        with urllib.request.urlopen(BASE + path, timeout=30) as response:
            return json.load(response)

    umb_raw = _read("PHerc0139/representations/umbilicus/20260102150214-umbilicus-20260826112529.json")
    tf_raw = _read("PHerc0139/transforms/20260102150214-to-20250728140407-r2/fit/transform.json")
    matrix = np.asarray(tf_raw["transformation_matrix"], dtype=np.float64)
    pts = np.asarray([[p["x"], p["y"], p["z"], 1.0] for p in umb_raw["control_points"]], dtype=np.float64)
    ctrl = [
        {"x": float(x), "y": float(y), "z": float(z), "score": 100}
        for x, y, z in sorted((pts @ matrix.T)[:, :3], key=lambda v: v[2])
    ]
    dst.write_text(json.dumps({"control_points": ctrl}, indent=2) + "\n")
    return dst


def load_tile_cache(cache: Path, scroll: str, roi: tuple[int, ...], z_vis: int):
    """Read the original PHerc0139 two-stage WSM cache without mutating any input."""
    meta = json.loads((cache / "cache_meta.json").read_text())
    if meta["scroll"] != scroll or tuple(meta["roi_zyx"]) != roi or meta["z_vis"] != z_vis:
        raise ValueError("Cache scroll, ROI or z slice does not match this benchmark")
    tiles = []
    for tile in meta["tiles"]:
        idx = int(tile["tile_idx"])
        folder = cache / "tiles"
        tiles.append({
            "origin_96_zyx": tuple(tile["origin_96_zyx"]),
            "origin_l0_zyx": tuple(tile["origin_l0_zyx"]),
            "phi_96": np.load(folder / f"phi_{idx:04d}.npy"),
            "band_96": np.load(folder / f"band_{idx:04d}.npy").astype(np.float32),
            "fg_96": np.load(folder / f"fg_{idx:04d}.npy"),
        })
    store = load_winding_store(cache / "wsm_store")
    if (len(tiles), store.num_rays, store.num_crossings) != (meta["tiles_used"], meta["wsm_rays"], meta["wsm_crossings"]):
        raise ValueError("Tile, ray or crossing counts do not match cache_meta.json")
    normals = load_wsm_normals_npz(cache / "wsm_normals.npz")
    return meta, tiles, store, normals["nrm"], normals["coh"], np.load(cache / "ct_vis_slice.npy")


class HFV4ContinuousCache:
    """Interpolate untwisted L2 values on the vertex grid used by export_vc3d_ome_zarr."""

    def __init__(self, hf_url: str, roi_zyx: tuple[int, int, int, int, int, int], umb, s_theta: float):
        import zarr

        z0, z1, y0, y1, x0, x1 = roi_zyx
        self.umb = umb
        self.s_theta = float(s_theta)
        store = hf_url
        if hf_url.startswith("https://"):
            import fsspec

            store = fsspec.get_mapper(hf_url)
        hz = zarr.open(store, mode="r")
        l2 = hz["2"]
        enc = dict(hz.attrs)["encoding"]
        scale = float(enc["scale"])
        off = float(enc["winding_offset_added"])
        self.cz0 = max(0, z0 // 4 - 2)
        self.cz1 = min(l2.shape[0], (z1 + 3) // 4 + 3)
        self.cy0 = max(0, y0 // 4 - 2)
        self.cy1 = min(l2.shape[1], (y1 + 3) // 4 + 3)
        self.cx0 = max(0, x0 // 4 - 2)
        self.cx1 = min(l2.shape[2], (x1 + 3) // 4 + 3)
        sub = np.asarray(l2[self.cz0 : self.cz1, self.cy0 : self.cy1, self.cx0 : self.cx1], dtype=np.uint16)
        w_tot = np.where(sub > 0, sub.astype(np.float64) * scale - off, np.nan)
        # Remove the angular term before interpolating across its branch cut.
        zz = (np.arange(self.cz0, self.cz1, dtype=np.float64)) * 4.0
        yy = (np.arange(self.cy0, self.cy1, dtype=np.float64)) * 4.0
        xx = (np.arange(self.cx0, self.cx1, dtype=np.float64)) * 4.0
        uyx = np.asarray(umb(zz), dtype=np.float64)  # (nz, 2)
        th_grid = np.arctan2(
            yy[None, :, None] - uyx[:, 0, None, None],
            xx[None, None, :] - uyx[:, 1, None, None],
        )
        self.wt_grid = w_tot - self.s_theta * (th_grid / (2.0 * np.pi))
        self.valid = np.isfinite(self.wt_grid).astype(np.float32)
        self.wt_grid[self.valid == 0] = 0

    def eval_wt_th(self, pts_zyx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        cz = pts_zyx[:, 0] / 4.0 - self.cz0
        cy = pts_zyx[:, 1] / 4.0 - self.cy0
        cx = pts_zyx[:, 2] / 4.0 - self.cx0
        inb = (
            (cz >= 0)
            & (cz <= self.wt_grid.shape[0] - 1.001)
            & (cy >= 0)
            & (cy <= self.wt_grid.shape[1] - 1.001)
            & (cx >= 0)
            & (cx <= self.wt_grid.shape[2] - 1.001)
        )
        wt = np.full(len(pts_zyx), np.nan, dtype=np.float64)
        if np.any(inb):
            vals = scipy.ndimage.map_coordinates(
                self.wt_grid, [cz[inb], cy[inb], cx[inb]], order=1, mode="nearest"
            )
            vm = scipy.ndimage.map_coordinates(
                self.valid, [cz[inb], cy[inb], cx[inb]], order=1, mode="constant", cval=0.0
            )
            vals[vm < 0.99] = np.nan
            wt[inb] = vals
        uyx = np.asarray(self.umb(pts_zyx[:, 0]), dtype=np.float64)
        th = np.arctan2(pts_zyx[:, 1] - uyx[:, 0], pts_zyx[:, 2] - uyx[:, 1])
        return wt, th

    def eval_w_total(self, pts_zyx: np.ndarray) -> np.ndarray:
        wt, th = self.eval_wt_th(pts_zyx)
        return wt + self.s_theta * (th / (2.0 * np.pi))

    def predict_relative(self, p1: np.ndarray, p2: np.ndarray) -> np.ndarray:
        wt1, th1 = self.eval_wt_th(p1)
        wt2, th2 = self.eval_wt_th(p2)
        dth = np.arctan2(np.sin(th2 - th1), np.cos(th2 - th1))
        return (wt2 - wt1) + self.s_theta * (dth / (2.0 * np.pi))
