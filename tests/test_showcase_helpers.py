"""Regression tests for method-neutral showcase crop selection and dynamic JSON loaders."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.generate_v4_real_data_showcase import (
    _scoped_disable_apex,
    build_xy_eval_grid,
    decode_binary_ink_mask,
    extract_masked_integer_contours,
    filter_in_frame_traces,
    format_ref_segments_legend_label,
    format_same_windings_legend_label,
    load_0332_2seed_means,
    load_ome_zarr_level_transform,
    load_ome_zarr_level_transform_exact,
    load_paris4_3seed_means,
    load_tifxyz_slice_traces,
    open_trusted_image_array,
    pixel_center_extent,
    render_high_contrast_ink,
    resolve_exact_level_z_index,
    sample_mask_pixel_centers,
    sample_mask_uniform_grid,
    select_symmetric_fiber_window,
    select_symmetric_ink_window,
)


def test_select_symmetric_fiber_window_is_order_invariant_and_in_bounds():
    rng = np.random.default_rng(7)
    a = rng.integers(40, 220, size=(1200, 4000), dtype=np.uint8)
    b = rng.integers(40, 220, size=(1200, 4000), dtype=np.uint8)
    # Put high contrast texture in a specific region of b only
    b[:, 1200:2200] = rng.integers(25, 255, size=(1200, 1000), dtype=np.uint8)

    w_ab = select_symmetric_fiber_window(a, b, crop_h=1000, crop_w=1200)
    w_ba = select_symmetric_fiber_window(b, a, crop_h=1000, crop_w=1200)
    assert w_ab == w_ba
    cy0, ch, cx0, cw = w_ab
    assert 0 <= cy0 and cy0 + ch <= 1200
    assert 0 <= cx0 and cx0 + cw <= 4000


def test_select_symmetric_fiber_window_handles_narrow_and_low_fill_images():
    # Narrower than crop_w: must return exact [0, pw] without truncation
    narrow_a = np.full((300, 500), 100, dtype=np.uint8)
    narrow_b = np.full((300, 500), 120, dtype=np.uint8)
    cy0, ch, cx0, cw = select_symmetric_fiber_window(narrow_a, narrow_b, crop_h=1100, crop_w=2400)
    assert (cy0, ch, cx0, cw) == (0, 300, 0, 500)

    # Low-fill fallback: filled band is 450 px wide inside a 600 px crop (<= 75% < 90% everywhere),
    # so EVERY candidate fails min_fill_thresh=0.90 and the fallback path MUST execute.
    low_a = np.zeros((400, 2000), dtype=np.uint8)
    low_b = np.zeros((400, 2000), dtype=np.uint8)
    low_a[:, 1000:1450] = 150
    low_b[:, 1000:1450] = 160
    for cx in range(200, 1201, 400):
        assert float((low_a[:, cx : cx + 600] > 20).mean()) < 0.90
    cy0, ch, cx0, cw = select_symmetric_fiber_window(low_a, low_b, crop_h=300, crop_w=600)
    assert 0 <= cx0 and cx0 + cw <= 2000
    assert cx0 == 1000
    assert select_symmetric_fiber_window(low_b, low_a, crop_h=300, crop_w=600) == (cy0, ch, cx0, cw)


def test_select_symmetric_ink_window_is_order_invariant(tmp_path: Path):
    m1 = np.zeros((100, 2000), dtype=np.uint8)
    m2 = np.zeros((100, 2000), dtype=np.uint8)
    m1[:, 200:500] = 255
    m2[:, 1100:1600] = 255
    p1, p2 = tmp_path / "m1.png", tmp_path / "m2.png"
    Image.fromarray(m1).save(p1)
    Image.fromarray(m2).save(p2)

    w12 = select_symmetric_ink_window(p1, p2, win_w=600)
    w21 = select_symmetric_ink_window(p2, p1, win_w=600)
    assert w12 == w21
    assert 0 <= w12[0] < w12[1] <= 2000


def test_binary_ink_mask_encodings_produce_identical_crops_and_overlays_and_reject_ambiguous(tmp_path: Path):
    import pytest

    bg = np.full((80, 1200), 140, dtype=np.uint8)
    bg_path = tmp_path / "strip.jpg"
    Image.fromarray(bg, mode="L").save(bg_path)

    fg_a = np.zeros((80, 1200), dtype=bool)
    fg_b = np.zeros((80, 1200), dtype=bool)
    fg_a[20:60, 150:320] = True
    fg_b[20:60, 720:980] = True

    paths: dict[str, tuple[Path, Path]] = {}
    # 0/255 uint8
    pa_255, pb_255 = tmp_path / "a_255.png", tmp_path / "b_255.png"
    Image.fromarray(fg_a.astype(np.uint8) * 255, mode="L").save(pa_255)
    Image.fromarray(fg_b.astype(np.uint8) * 255, mode="L").save(pb_255)
    paths["0_255"] = (pa_255, pb_255)
    # 0/1 uint8
    pa_01, pb_01 = tmp_path / "a_01.png", tmp_path / "b_01.png"
    Image.fromarray(fg_a.astype(np.uint8), mode="L").save(pa_01)
    Image.fromarray(fg_b.astype(np.uint8), mode="L").save(pb_01)
    paths["0_1"] = (pa_01, pb_01)
    # 1-bit mode="1"
    pa_1b, pb_1b = tmp_path / "a_1b.png", tmp_path / "b_1b.png"
    Image.fromarray(fg_a).convert("1").save(pa_1b)
    Image.fromarray(fg_b).convert("1").save(pb_1b)
    paths["1bit"] = (pa_1b, pb_1b)

    ref_win = select_symmetric_ink_window(pa_255, pb_255, win_w=400)
    ref_ov = render_high_contrast_ink(bg_path, pb_255, ref_win[0], ref_win[1])
    # Red foreground pixels [255, 56, 30] MUST be visible in the selected crop
    red_fg_mask = (ref_ov[..., 0] >= 250) & (ref_ov[..., 1] <= 60) & (ref_ov[..., 2] <= 35)
    assert int(red_fg_mask.sum()) == int(fg_b[:, ref_win[0] : ref_win[1]].sum()) > 0

    for enc, (pa, pb) in paths.items():
        assert np.array_equal(decode_binary_ink_mask(pa), fg_a), f"decode mismatch for {enc} a"
        assert np.array_equal(decode_binary_ink_mask(pb), fg_b), f"decode mismatch for {enc} b"
        assert select_symmetric_ink_window(pa, pb, win_w=400) == ref_win
        assert select_symmetric_ink_window(pb, pa, win_w=400) == ref_win
        ov = render_high_contrast_ink(bg_path, pb, ref_win[0], ref_win[1])
        assert np.array_equal(ov, ref_ov), f"overlay mismatch for {enc}"

    # Ambiguous or unsupported mask encodings must be rejected explicitly
    for name, img_obj, match_pat in [
        ("gray_128.png", Image.fromarray(np.where(fg_a, 128, 0).astype(np.uint8), mode="L"), "Ambiguous or unsupported"),
        ("mixed_01_255.png", Image.fromarray(np.where(fg_a, 1, np.where(fg_b, 255, 0)).astype(np.uint8), mode="L"), "Ambiguous or unsupported"),
        ("color_rgb.png", Image.fromarray(np.stack([fg_a.astype(np.uint8) * 255, np.zeros_like(fg_a, dtype=np.uint8), np.zeros_like(fg_a, dtype=np.uint8)], axis=-1), mode="RGB"), "non-grayscale RGB"),
        ("translucent_rgba.png", Image.fromarray(np.stack([fg_a.astype(np.uint8) * 255, fg_a.astype(np.uint8) * 255, fg_a.astype(np.uint8) * 255, np.full_like(fg_a, 128, dtype=np.uint8)], axis=-1), mode="RGBA"), "non-opaque RGBA"),
        ("palette.png", Image.fromarray(fg_a.astype(np.uint8), mode="L").convert("P"), "Unsupported PNG color_type"),
    ]:
        bad_p = tmp_path / name
        img_obj.save(bad_p)
        with pytest.raises(ValueError, match=match_pat):
            decode_binary_ink_mask(bad_p)

    # Low-level PNG fixtures: 16-bit grayscale (decoded as mode "I" by Pillow) 0/65535 & 0/1 MUST succeed,
    # while 16-bit RGB/RGBA/LA (which Pillow silently truncates to 8-bit), tRNS transparency, and 4-bit grayscale MUST fail.
    import struct
    import zlib

    def _write_raw_png(path: Path, width: int, height: int, bit_depth: int, color_type: int, raw_rows: bytes, extra_chunks: list[tuple[bytes, bytes]] | None = None) -> None:
        def _chunk(ctype: bytes, data: bytes) -> bytes:
            return struct.pack(">I", len(data)) + ctype + data + struct.pack(">I", zlib.crc32(ctype + data) & 0xFFFFFFFF)

        ihdr = struct.pack(">IIBBBBB", width, height, bit_depth, color_type, 0, 0, 0)
        parts = [b"\x89PNG\r\n\x1a\n", _chunk(b"IHDR", ihdr)]
        for ctype, cdata in extra_chunks or []:
            parts.append(_chunk(ctype, cdata))
        parts.append(_chunk(b"IDAT", zlib.compress(raw_rows)))
        parts.append(_chunk(b"IEND", b""))
        path.write_bytes(b"".join(parts))

    small_fg = np.array([[False, True], [True, False]], dtype=bool)
    # 16-bit grayscale 0/65535 (decoded as mode "I")
    p_u16_max = tmp_path / "gray16_65535.png"
    rows_u16_max = b"".join(b"\x00" + np.where(row, 65535, 0).astype(">u2").tobytes() for row in small_fg)
    _write_raw_png(p_u16_max, 2, 2, 16, 0, rows_u16_max)
    assert np.array_equal(decode_binary_ink_mask(p_u16_max), small_fg)
    # 16-bit grayscale 0/1 (decoded as mode "I")
    p_u16_01 = tmp_path / "gray16_01.png"
    rows_u16_01 = b"".join(b"\x00" + np.where(row, 1, 0).astype(">u2").tobytes() for row in small_fg)
    _write_raw_png(p_u16_01, 2, 2, 16, 0, rows_u16_01)
    assert np.array_equal(decode_binary_ink_mask(p_u16_01), small_fg)
    # 16-bit grayscale 0/255 is ambiguous in 16-bit space -> rejected
    p_u16_255 = tmp_path / "gray16_255.png"
    rows_u16_255 = b"".join(b"\x00" + np.where(row, 255, 0).astype(">u2").tobytes() for row in small_fg)
    _write_raw_png(p_u16_255, 2, 2, 16, 0, rows_u16_255)
    with pytest.raises(ValueError, match="Ambiguous or unsupported"):
        decode_binary_ink_mask(p_u16_255)
    # 16-bit RGB (0/1) -> rejected before Pillow 8-bit truncation
    p_rgb16 = tmp_path / "rgb16_01.png"
    rows_rgb16 = b"".join(b"\x00" + np.repeat(np.where(row, 1, 0).astype(">u2"), 3).tobytes() for row in small_fg)
    _write_raw_png(p_rgb16, 2, 2, 16, 2, rows_rgb16)
    with pytest.raises(ValueError, match="16-bit multichannel PNG"):
        decode_binary_ink_mask(p_rgb16)
    # 16-bit RGBA (alpha=65534) -> rejected before Pillow 8-bit truncation to 255
    p_rgba16 = tmp_path / "rgba16_65534.png"
    rows_rgba16 = b"".join(
        b"\x00" + np.array([[65535 if v else 0, 65535 if v else 0, 65535 if v else 0, 65534] for v in row], dtype=">u2").tobytes()
        for row in small_fg
    )
    _write_raw_png(p_rgba16, 2, 2, 16, 6, rows_rgba16)
    with pytest.raises(ValueError, match="16-bit multichannel PNG"):
        decode_binary_ink_mask(p_rgba16)
    # 16-bit LA -> rejected
    p_la16 = tmp_path / "la16.png"
    rows_la16 = b"".join(
        b"\x00" + np.array([[65535 if v else 0, 65534] for v in row], dtype=">u2").tobytes()
        for row in small_fg
    )
    _write_raw_png(p_la16, 2, 2, 16, 4, rows_la16)
    with pytest.raises(ValueError, match="16-bit multichannel PNG"):
        decode_binary_ink_mask(p_la16)
    # 8-bit grayscale PNG with tRNS transparency chunk -> rejected
    p_trns = tmp_path / "gray8_trns.png"
    rows_g8 = b"".join(b"\x00" + np.where(row, 255, 0).astype(np.uint8).tobytes() for row in small_fg)
    _write_raw_png(p_trns, 2, 2, 8, 0, rows_g8, extra_chunks=[(b"tRNS", struct.pack(">H", 0))])
    with pytest.raises(ValueError, match="tRNS"):
        decode_binary_ink_mask(p_trns)
    # 4-bit grayscale PNG -> rejected
    p_g4 = tmp_path / "gray4.png"
    _write_raw_png(p_g4, 2, 2, 4, 0, b"\x00\x0f\x00\xf0")
    with pytest.raises(ValueError, match="Unsupported grayscale PNG bit depth"):
        decode_binary_ink_mask(p_g4)
    # Non-PNG mask file (e.g. BMP/TIFF) -> rejected before Pillow decoding
    p_bmp = tmp_path / "mask.bmp"
    Image.fromarray(fg_a.astype(np.uint8) * 255, mode="L").save(p_bmp, format="BMP")
    with pytest.raises(ValueError, match="missing PNG signature"):
        decode_binary_ink_mask(p_bmp)

    # Full strip/mask shape mismatch and out-of-range crop bounds must fail BEFORE slicing
    short_mask = tmp_path / "short_mask.png"
    Image.fromarray(np.zeros((80, 900), dtype=np.uint8), mode="L").save(short_mask)
    with pytest.raises(ValueError, match="Full papyrus strip shape"):
        render_high_contrast_ink(bg_path, short_mask, 0, 400)
    with pytest.raises(ValueError, match="out of range for full width"):
        render_high_contrast_ink(bg_path, pb_255, 0, 1500)
    with pytest.raises(ValueError, match="out of range for full width"):
        render_high_contrast_ink(bg_path, pb_255, -10, 400)
    with pytest.raises(ValueError, match="out of range for full width"):
        render_high_contrast_ink(bg_path, pb_255, 400, 400)

    # Incomplete .tifxyz reference segment (missing x.tif), empty inventory, missing segment dir vs manifest,
    # malformed IHDR length (!= 13), and corrupt IHDR CRC32 must all raise ValueError explicitly.
    bad_ihdr_len = tmp_path / "bad_ihdr_len.png"
    bad_ihdr_len.write_bytes(
        b"\x89PNG\r\n\x1a\n" + struct.pack(">I", 12) + b"IHDR" + b"\x00" * 12 + struct.pack(">I", 0) + b"\x00" * 8
    )
    with pytest.raises(ValueError, match="Malformed PNG IHDR"):
        decode_binary_ink_mask(bad_ihdr_len)
    bad_ihdr_crc = tmp_path / "bad_ihdr_crc.png"
    good_bytes = bytearray(p_u16_max.read_bytes())
    good_bytes[32] ^= 0xFF  # flip last byte of IHDR CRC32
    bad_ihdr_crc.write_bytes(bytes(good_bytes))
    with pytest.raises(ValueError, match="Corrupt PNG IHDR CRC32"):
        decode_binary_ink_mask(bad_ihdr_crc)

    empty_seg_root = tmp_path / "empty_segs"
    empty_seg_root.mkdir()
    with pytest.raises(ValueError, match="Empty .tifxyz reference segment inventory"):
        load_tifxyz_slice_traces(empty_seg_root, z_target=5120.0)

    seg_root = tmp_path / "incomplete_segs"
    seg_a = seg_root / "seg_001"
    seg_a.mkdir(parents=True)
    (seg_a / "z.tif").write_bytes(b"placeholder")
    (seg_a / "y.tif").write_bytes(b"placeholder")
    with pytest.raises(ValueError, match="Reference segment identity mismatch.*missing=seg_002"):
        load_tifxyz_slice_traces(seg_root, z_target=5120.0, expected_seg_names=["seg_001", "seg_002"])
    # Same-count identity substitution (replacing seg_002 with unrelated complete dir seg_999) MUST fail!
    seg_sub = seg_root / "seg_999"
    seg_sub.mkdir()
    for fname in ("z.tif", "y.tif", "x.tif"):
        (seg_sub / fname).write_bytes(b"placeholder")
    with pytest.raises(ValueError, match="Reference segment identity mismatch.*missing=seg_002.*unexpected=seg_999"):
        load_tifxyz_slice_traces(seg_root, z_target=5120.0, expected_seg_count=2, expected_seg_names=["seg_001", "seg_002"])
    seg_sub_files = list(seg_sub.iterdir())
    for fp in seg_sub_files:
        fp.unlink()
    seg_sub.rmdir()
    with pytest.raises(ValueError, match="Reference segment inventory mismatch.*found 1, expected 2"):
        load_tifxyz_slice_traces(seg_root, z_target=5120.0, expected_seg_count=2)
    with pytest.raises(ValueError, match="Incomplete .tifxyz reference segment.*missing x.tif"):
        load_tifxyz_slice_traces(seg_root, z_target=5120.0, expected_seg_count=1, expected_seg_names=["seg_001"])


def test_dynamic_json_loaders_match_committed_results():
    p4 = load_paris4_3seed_means(REPO_ROOT / "results/v4", REPO_ROOT / "results")
    assert 1.19 < p4["raw_rw"] < 1.21
    assert 0.68 < p4["v4_rw"] < 0.70
    assert 15.9 < p4["raw_vp"] < 16.1
    assert 28.4 < p4["v3_vp"] < 28.6
    assert 31.4 < p4["v4_vp"] < 31.6
    assert 23.0 < p4["ink_pct"] < 23.6

    s32 = load_0332_2seed_means(REPO_ROOT / "results/v4", REPO_ROOT / "results")
    assert 0.40 < s32["raw_ink"] < 0.42
    assert 0.76 < s32["v4_ink"] < 0.78
    assert 89.0 < s32["ink_pct"] < 90.0
    assert -59.0 < s32["jumps_pct"] < -58.0


def test_radial_segment_count_parity_v3_vs_v4():
    import json

    v3 = json.loads((REPO_ROOT / "results/v3_multiscroll_eval.json").read_text())
    v4 = json.loads((REPO_ROOT / "results/v4/v4_6scrolls_summary.json").read_text())["scrolls"]
    for scroll in ("PHerc0139", "PHerc0211", "PHerc0800"):
        assert int(v3[scroll]["segment_eval"]["num_segments_eval"]) == int(v4[scroll]["segments"]["n_seg"])


def test_select_symmetric_fiber_window_uses_min_width_across_unequal_unrolls():
    # Differently sized unrolls: shared pixel-coordinate window must stay within min(w_a, w_b)
    rng = np.random.default_rng(13)
    a = rng.integers(50, 200, size=(500, 2600), dtype=np.uint8)
    b = rng.integers(50, 200, size=(500, 3100), dtype=np.uint8)
    w_ab = select_symmetric_fiber_window(a, b, crop_h=400, crop_w=800)
    w_ba = select_symmetric_fiber_window(b, a, crop_h=400, crop_w=800)
    assert w_ab == w_ba
    cy0, ch, cx0, cw = w_ab
    assert 0 <= cx0 and cx0 + cw <= 2600
    assert (cx0 - 260) % 400 == 0  # sampled at 10% margin (260) and 400-px stride


def test_extract_masked_integer_contours_avoids_missed_and_spurious_crossings():
    # Linear ramp with step 0.36/cell crosses integer levels 1..14 across x in [0, 40]:
    # pre-masking cos(2*pi*W) > 0 drops crossings when one side has cos <= 0, whereas crossing-aware
    # extraction preserves EVERY distinct integer level 1..14 with exact x position and full-height continuity.
    xs = np.linspace(0.0, 40.0, 41)
    ys = np.linspace(0.0, 20.0, 21)
    xx, _yy = np.meshgrid(xs, ys)
    w_grid = 0.25 + 0.36 * xx  # crosses W = 1, 2, ..., 14 (x = (k - 0.25) / 0.36)

    polys = extract_masked_integer_contours(xs, ys, w_grid, fg_mask_grid=None)
    assert len(polys) == 14
    levels_found: set[int] = set()
    for wx, wy in polys:
        w_at_line = 0.25 + 0.36 * wx
        frac_err = np.abs(w_at_line - np.round(w_at_line))
        assert float(frac_err.max()) < 0.05
        level = int(round(float(np.mean(w_at_line))))
        levels_found.add(level)
        expected_x = (level - 0.25) / 0.36
        assert float(np.max(np.abs(wx - expected_x))) < 0.15
        # Continuous from bottom to top of the domain (y in [0, 20])
        assert float(wy.min()) <= 0.05 and float(wy.max()) >= 19.95
    assert levels_found == set(range(1, 15))

    # Foreground mask x >= 20.0 retains strictly levels 8..14 (level 7 is at x=18.75, level 8 at x=21.53)
    fg = xx >= 20.0
    masked_polys = extract_masked_integer_contours(xs, ys, w_grid, fg_mask_grid=fg)
    assert len(masked_polys) == 7
    masked_levels: set[int] = set()
    for wx, wy in masked_polys:
        w_at_line = 0.25 + 0.36 * wx
        level = int(round(float(np.mean(w_at_line))))
        masked_levels.add(level)
        expected_x = (level - 0.25) / 0.36
        assert float(np.max(np.abs(wx - expected_x))) < 0.15
        assert float(wy.min()) <= 0.05 and float(wy.max()) >= 19.95
    assert masked_levels == set(range(8, 15))

    # Mismatched fg_mask_grid shape must raise ValueError explicitly
    import pytest

    with pytest.raises(ValueError, match="fg_mask_grid shape"):
        extract_masked_integer_contours(xs, ys, w_grid, fg_mask_grid=np.ones((5, 5), dtype=bool))


def test_pillow_limit_is_not_globally_disabled_and_validates_bounds(tmp_path: Path, monkeypatch):
    import importlib
    import pytest
    import scripts.generate_v4_real_data_showcase as mod

    # Reloading generate_v4_real_data_showcase must NEVER disable Pillow's decompression-bomb limit
    # (isolate from earlier test modules in the same pytest session that may touch Image.MAX_IMAGE_PIXELS).
    sentinel_limit = 89_478_485
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", sentinel_limit)
    importlib.reload(mod)
    assert Image.MAX_IMAGE_PIXELS == sentinel_limit

    p = tmp_path / "tiny.png"
    Image.fromarray(np.full((40, 50), 128, dtype=np.uint8)).save(p)

    arr = mod.open_trusted_image_array(p, max_pixels=10_000)
    assert arr.shape == (40, 50)
    assert Image.MAX_IMAGE_PIXELS == sentinel_limit

    with pytest.raises((ValueError, Image.DecompressionBombError)):
        mod.open_trusted_image_array(p, max_pixels=500)
    assert Image.MAX_IMAGE_PIXELS == sentinel_limit


def test_filter_in_frame_traces_preserves_sparse_and_partially_visible_traces():
    # Sparse 1-point trace inside frame, partially visible 3-point trace (2 inside, 1 outside),
    # and completely out-of-frame trace: no arbitrary minimum point-count threshold drops real traces.
    traces = [
        (np.array([50.0]), np.array([60.0]), "sparse_1pt"),
        (np.array([95.0, 100.0, 120.0]), np.array([50.0, 50.0, 50.0]), "partial_3pt"),
        (np.array([500.0, 510.0]), np.array([500.0, 510.0]), "outside"),
    ]
    vis = filter_in_frame_traces(traces, x0=0.0, x1=100.0, y0=0.0, y1=100.0)
    assert [name for _, _, name in vis] == ["sparse_1pt", "partial_3pt"]
    assert vis[0][0].tolist() == [50.0]
    assert vis[1][0].tolist() == [95.0]


def test_pixel_center_extent_and_mask_sampling_align_exactly():
    # For both scale=1.0 (Plate 1 native L2) and scale=4.0 (Plate 2 L2->L0), including non-zero translation:
    # pixel (row=i, col=j) of an (H, W) array has Matplotlib center at left + (j+0.5)*sx, top + (i+0.5)*sy.
    for sx, sy, x0, y0, h, w in ((1.0, 1.0, 100.0, 200.0, 10, 12), (4.0, 4.0, 412.5, 806.5, 10, 12)):
        x1 = x0 + w * sx
        y1 = y0 + h * sy
        left, right, bottom, top = pixel_center_extent(x0, x1, y0, y1, scale_x=sx, scale_y=sy)
        assert abs((left + 0.5 * sx) - x0) < 1e-9
        assert abs((top + 0.5 * sy) - y0) < 1e-9
        assert abs((right - 0.5 * sx) - (x0 + (w - 1) * sx)) < 1e-9
        assert abs((bottom - 0.5 * sy) - (y0 + (h - 1) * sy)) < 1e-9

        mask = np.zeros((h, w), dtype=bool)
        mask[3, 5] = True
        xs = np.array([x0 + j * sx for j in range(w)], dtype=np.float64)
        ys = np.array([y0 + i * sy for i in range(h)], dtype=np.float64)
        sampled = sample_mask_pixel_centers(mask, xs, ys, x0=x0, y0=y0, scale_x=sx, scale_y=sy)
        assert sampled.shape == (h, w)
        assert np.array_equal(sampled, mask)


def test_load_ome_zarr_level_transform_reads_scale_and_translation(tmp_path: Path):
    import json
    import pytest

    zroot = tmp_path / "vol.zarr"
    zroot.mkdir()
    # Non-identity L0 (scale=[2, 2, 2], translation=[10, 4, 2]) composed with L2 (scale=[8, 8, 8], translation=[34, 21, 11])
    # => relative L2->L0 transform: scale_rel = (4, 4, 4), trans_rel = ((34-10)/2, (21-4)/2, (11-2)/2) = (12.0, 8.5, 4.5)
    (zroot / ".zattrs").write_text(
        json.dumps(
            {
                "multiscales": [
                    {
                        "datasets": [
                            {
                                "path": "0",
                                "coordinateTransformations": [
                                    {"type": "scale", "scale": [2.0, 2.0, 2.0]},
                                    {"type": "translation", "translation": [10.0, 4.0, 2.0]},
                                ],
                            },
                            {
                                "path": "2",
                                "coordinateTransformations": [
                                    {"type": "scale", "scale": [8.0, 8.0, 8.0]},
                                    {"type": "translation", "translation": [34.0, 21.0, 11.0]},
                                ],
                            },
                        ]
                    }
                ]
            }
        )
    )
    scale, trans = load_ome_zarr_level_transform(zroot, "2", ref_level_path="0")
    assert scale == (4.0, 4.0, 4.0)
    assert trans == (12.0, 8.5, 4.5)
    scale0, trans0 = load_ome_zarr_level_transform(zroot, "0", ref_level_path="0")
    assert scale0 == (1.0, 1.0, 1.0)
    assert trans0 == (0.0, 0.0, 0.0)

    # Exact integer Z mapping succeeds; fractional, out-of-bounds, and overflowing finite Z parameters raise ValueError
    assert resolve_exact_level_z_index(52.0, scale[0], trans[0], depth_lvl=100) == 10
    with pytest.raises(ValueError, match="fractional"):
        resolve_exact_level_z_index(53.0, scale[0], trans[0], depth_lvl=100)
    with pytest.raises(ValueError, match="out of bounds"):
        resolve_exact_level_z_index(500.0, scale[0], trans[0], depth_lvl=100)
    with pytest.raises(ValueError, match="overflowed to non-finite"):
        resolve_exact_level_z_index(1e308, 1.0, -1e308, depth_lvl=100)
    with pytest.raises(ValueError, match="overflowed to non-finite"):
        resolve_exact_level_z_index(1e200, 1e-200, 0.0, depth_lvl=100)
    with pytest.raises(ValueError, match="exceeds exact float64 precision"):
        resolve_exact_level_z_index(10**400, 1.0, 0.0, depth_lvl=100)
    with pytest.raises(ValueError, match="exceeds exact float64 precision"):
        resolve_exact_level_z_index(9007199254740993, 1.0, 0.0, depth_lvl=100)
    # Reference-frame plane discrepancy must be rejected even when level-frame delta <= tol
    with pytest.raises(ValueError, match="reconstructed reference-frame plane"):
        resolve_exact_level_z_index(5120, 1e10, 0, 100)
    # Overflowing reconstructed reference-frame coordinate must raise ValueError cleanly (never leak OverflowError)
    with pytest.raises(ValueError, match="reconstructed reference-frame plane"):
        resolve_exact_level_z_index(sys.float_info.max, sys.float_info.max, 1e300, depth_lvl=2)

    # Valid subnormal JSON scales (1e-309 and 4e-309) within float64 precision bounds compose cleanly to exact relative scale 4.0
    sub_valid_root = tmp_path / "sub_valid.zarr"
    sub_valid_root.mkdir()
    (sub_valid_root / ".zattrs").write_text(
        '{"multiscales": [{"datasets": ['
        '{"path": "0", "coordinateTransformations": [{"type": "scale", "scale": [1e-309, 1e-309, 1e-309]}]},'
        '{"path": "2", "coordinateTransformations": [{"type": "scale", "scale": [4e-309, 4e-309, 4e-309]}]}'
        ']}]}'
    )
    assert load_ome_zarr_level_transform(sub_valid_root, "2", ref_level_path="0") == ((4.0, 4.0, 4.0), (0.0, 0.0, 0.0))

    # Raw JSON decimal literal 9007199254740993.0 (which default json.loads silently rounds to 9007199254740992.0)
    # must be parsed with preserved precision and rejected as lossy float64 conversion.
    lossy_float_root = tmp_path / "lossy_float_literal.zarr"
    lossy_float_root.mkdir()
    (lossy_float_root / ".zattrs").write_text(
        '{"multiscales": [{"datasets": ['
        '{"path": "0", "coordinateTransformations": [{"type": "scale", "scale": [1, 1, 1]}, {"type": "translation", "translation": [9007199254740992.0, 0, 0]}]},'
        '{"path": "2", "coordinateTransformations": [{"type": "scale", "scale": [1, 1, 1]}, {"type": "translation", "translation": [9007199254740993.0, 0, 0]}]}'
        ']}]}'
    )
    with pytest.raises(ValueError, match="loses float64 precision"):
        load_ome_zarr_level_transform(lossy_float_root, "2", ref_level_path="0")

    # Composed physical translation precision loss: global translation 2^53 + dataset translation 1 -> 2^53 + 1
    lossy_phys_root = tmp_path / "lossy_phys_translation.zarr"
    lossy_phys_root.mkdir()
    (lossy_phys_root / ".zattrs").write_text(
        json.dumps(
            {
                "multiscales": [
                    {
                        "coordinateTransformations": [{"type": "translation", "translation": [1 << 53, 0, 0]}],
                        "datasets": [
                            {
                                "path": "0",
                                "coordinateTransformations": [
                                    {"type": "scale", "scale": [1, 1, 1]},
                                    {"type": "translation", "translation": [0, 0, 0]},
                                ],
                            },
                            {
                                "path": "2",
                                "coordinateTransformations": [
                                    {"type": "scale", "scale": [4, 4, 4]},
                                    {"type": "translation", "translation": [1, 0, 0]},
                                ],
                            },
                        ],
                    }
                ]
            }
        )
    )
    with pytest.raises(ValueError, match="composed physical translation.*loses float64 precision"):
        load_ome_zarr_level_transform_exact(lossy_phys_root, "2", ref_level_path="0")

    # Relative-scale rounding counterexample:
    # Z scales 1e-11 and 1.00000000000000005 with translations 0.9999999488 and 0 produce exact relative scale
    # 100000000000.000005 and relative translation -99999994880; at z_l0=5120, index 1 reconstructs 5120.000005
    # (exceeding ref_tol=1e-6). Both exact Fraction resolution AND float64 transform export MUST reject it.
    rel_scale_round_root = tmp_path / "rel_scale_rounding.zarr"
    rel_scale_round_root.mkdir()
    (rel_scale_round_root / ".zattrs").write_text(
        '{"multiscales": [{"datasets": ['
        '{"path": "0", "coordinateTransformations": [{"type": "scale", "scale": [1e-11, 1, 1]}, {"type": "translation", "translation": [0.9999999488, 0, 0]}]},'
        '{"path": "2", "coordinateTransformations": [{"type": "scale", "scale": [1.00000000000000005, 1, 1]}, {"type": "translation", "translation": [0, 0, 0]}]}'
        ']}]}'
    )
    scale_ex, trans_ex = load_ome_zarr_level_transform_exact(rel_scale_round_root, "2", ref_level_path="0")
    with pytest.raises(ValueError, match="reconstructed reference-frame plane"):
        resolve_exact_level_z_index(5120, scale_ex[0], trans_ex[0], depth_lvl=100)
    with pytest.raises(ValueError, match="composed relative scale.*loses float64 precision"):
        load_ome_zarr_level_transform(rel_scale_round_root, "2", ref_level_path="0")

    # Signed translation underflow to zero (1e-308 / 1e16 = 1e-324 -> 0.0) and subnormal relative-error loss (-1e-308 / 1e12 = -1e-320)
    underflow_tr_root = tmp_path / "underflow_tr.zarr"
    underflow_tr_root.mkdir()
    (underflow_tr_root / ".zattrs").write_text(
        '{"multiscales": [{"datasets": ['
        '{"path": "0", "coordinateTransformations": [{"type": "scale", "scale": [1e16, 1, 1]}, {"type": "translation", "translation": [0, 0, 0]}]},'
        '{"path": "2", "coordinateTransformations": [{"type": "scale", "scale": [1e16, 4, 4]}, {"type": "translation", "translation": [1e-308, 0, 0]}]}'
        ']}]}'
    )
    with pytest.raises(ValueError, match="underflowed to zero"):
        load_ome_zarr_level_transform_exact(underflow_tr_root, "2", ref_level_path="0")

    subnormal_tr_root = tmp_path / "subnormal_tr.zarr"
    subnormal_tr_root.mkdir()
    (subnormal_tr_root / ".zattrs").write_text(
        '{"multiscales": [{"datasets": ['
        '{"path": "0", "coordinateTransformations": [{"type": "scale", "scale": [1e12, 1, 1]}, {"type": "translation", "translation": [0, 0, 0]}]},'
        '{"path": "2", "coordinateTransformations": [{"type": "scale", "scale": [1e12, 4, 4]}, {"type": "translation", "translation": [-1e-308, 0, 0]}]}'
        ']}]}'
    )
    with pytest.raises(ValueError, match="loses relative float64 precision"):
        load_ome_zarr_level_transform(subnormal_tr_root, "2", ref_level_path="0")

    # XY evaluation grid preserves float64 precision at large translations (where float32 collapses)
    # and explicitly rejects extreme translations where even float64 coordinates collapse.
    ys_large, xs_large, y0_l, y1_l, x0_l, x1_l = build_xy_eval_grid(
        0, 360, 0, 360, sy=1.0, sx=1.0, ty=1e8, tx=-1e8, n_y=360, n_x=360
    )
    assert ys_large.dtype == np.float64 and xs_large.dtype == np.float64
    assert np.all(np.diff(ys_large) > 0.0) and np.all(np.diff(xs_large) > 0.0)
    assert y0_l == 1e8 and y1_l == 1e8 + 360.0 and x0_l == -1e8 and x1_l == -1e8 + 360.0

    with pytest.raises(ValueError, match="sub-pixel precision"):
        build_xy_eval_grid(0, 360, 0, 360, sy=1.0, sx=1.0, ty=1e16, tx=0.0, n_y=360, n_x=360)
    # Downsampled XY grid misregistration case (ty=1e16, sy=1, y=[0,1002), n_y=360):
    # even though linspace step (~2.79) > ulp(1e16)=2.0 passes monotonicity, native pixel 1001 rounds to 1000.
    with pytest.raises(ValueError, match="sub-pixel precision"):
        build_xy_eval_grid(0, 1002, 0, 1002, sy=1.0, sx=1.0, ty=1e16, tx=0.0, n_y=360, n_x=360)

    # Single-rounded exact rational grid samples satisfy <= 0.5e-6 native-pixel error even near the ULP boundary:
    # counterexample y2_0=1, y2_1=11, sy=1+2**-21, ty=5e9, n_y=3 (where float linspace gave ~7.15e-7 native-pixel error).
    from fractions import Fraction

    sy_ce = Fraction(1, 1) + Fraction(1, 1 << 21)
    ty_ce = Fraction(5_000_000_000, 1)
    ys_ce, _xs_ce, *_ = build_xy_eval_grid(1, 11, 0, 10, sy=sy_ce, sx=1.0, ty=ty_ce, tx=0.0, n_y=3, n_x=3)
    exact_mid = ty_ce + Fraction(11, 2) * sy_ce
    mid_err_native_px = abs(Fraction(float(ys_ce[1])) - exact_mid) / sy_ce
    assert mid_err_native_px <= Fraction(1, 2_000_000)

    # Exact rational extent edges also satisfy <= 0.5e-6 native-pixel error near the ULP boundary
    ext_ce = pixel_center_extent(
        Fraction(0, 1),
        Fraction(10, 1),
        ty_ce + sy_ce,
        ty_ce + 11 * sy_ce,
        scale_x=Fraction(1, 1),
        scale_y=sy_ce,
    )
    assert abs(Fraction(ext_ce[3]) - (ty_ce + sy_ce - sy_ce / 2)) / sy_ce <= Fraction(1, 2_000_000)
    assert abs(Fraction(ext_ce[2]) - (ty_ce + 11 * sy_ce - sy_ce / 2)) / sy_ce <= Fraction(1, 2_000_000)

    # Subnormal scale counterexample (sy = 600001 / 2^1074): float64 rounding of sy * 1e-6 rounds up to 2^-1074,
    # so exact Fraction comparison MUST reject both Y and X subnormal scales whose ULP exceeds sy / 1e6.
    sub_scale = Fraction(600001, 1 << 1074)
    with pytest.raises(ValueError, match="sub-pixel precision"):
        build_xy_eval_grid(0, 2, 0, 2, sy=sub_scale, sx=1.0, ty=0, tx=0, n_y=3, n_x=3)
    with pytest.raises(ValueError, match="sub-pixel precision"):
        build_xy_eval_grid(0, 2, 0, 2, sy=1.0, sx=sub_scale, ty=0, tx=0, n_y=3, n_x=3)

    # Coordinate/extent span overflow counterexample (finite endpoints spanning > float64 max, e.g. -2^1023..+2^1023):
    # must be rejected on both Y and X in build_xy_eval_grid, pixel_center_extent, and sample_mask_pixel_centers.
    big_s = Fraction(1 << 1022, 1)
    big_t = Fraction(-(1 << 1023), 1)
    with pytest.raises(ValueError, match="span overflowed"):
        build_xy_eval_grid(0, 5, 0, 5, sy=big_s, sx=1.0, ty=big_t, tx=0.0, n_y=5, n_x=5)
    with pytest.raises(ValueError, match="span overflowed"):
        build_xy_eval_grid(0, 5, 0, 5, sy=1.0, sx=big_s, ty=0.0, tx=big_t, n_y=5, n_x=5)
    with pytest.raises(ValueError, match="span overflowed"):
        pixel_center_extent(0.0, 4.0, float(big_t), float(big_t + 4 * big_s), scale_x=1.0, scale_y=float(big_s))
    with pytest.raises(ValueError, match="span overflowed"):
        pixel_center_extent(float(big_t), float(big_t + 4 * big_s), 0.0, 4.0, scale_x=float(big_s), scale_y=1.0)
    mask5 = np.eye(5, dtype=bool)
    big_coords = np.array([float(big_t + k * big_s) for k in range(5)], dtype=np.float64)
    small_coords = np.arange(5, dtype=np.float64)
    with pytest.raises(ValueError, match="Non-finite intermediate coordinate index"):
        sample_mask_pixel_centers(mask5, small_coords, big_coords, x0=0.0, y0=float(big_t), scale_x=1.0, scale_y=float(big_s))
    with pytest.raises(ValueError, match="Non-finite intermediate coordinate index"):
        sample_mask_pixel_centers(mask5, big_coords, small_coords, x0=float(big_t), y0=0.0, scale_x=float(big_s), scale_y=1.0)

    # Lossy int64 coordinate misindexing counterexample (x0=2^53, xs=[2^53+1] int64, scale=1 -> must reject on both X and Y)
    with pytest.raises(ValueError, match="exact float64 precision"):
        sample_mask_pixel_centers(
            mask5, np.array([(1 << 53) + 1], dtype=np.int64), np.array([0], dtype=np.int64), x0=1 << 53, y0=0, scale_x=1.0, scale_y=1.0
        )
    with pytest.raises(ValueError, match="exact float64 precision"):
        sample_mask_pixel_centers(
            mask5, np.array([0], dtype=np.int64), np.array([(1 << 53) + 1], dtype=np.int64), x0=0, y0=1 << 53, scale_x=1.0, scale_y=1.0
        )
    # Object-dtype Decimal/Fraction and extended-precision (longdouble) arrays near half-pixel boundaries must be rejected on both X and Y
    from decimal import Decimal

    dec_half = np.array([Decimal("0.50000000000000001")], dtype=object)
    with pytest.raises(ValueError, match="Unsupported or potentially lossy coordinate dtype"):
        sample_mask_pixel_centers(mask5, dec_half, np.array([0.0]), x0=0.0, y0=0.0, scale_x=1.0, scale_y=1.0)
    with pytest.raises(ValueError, match="Unsupported or potentially lossy coordinate dtype"):
        sample_mask_pixel_centers(mask5, np.array([0.0]), dec_half, x0=0.0, y0=0.0, scale_x=1.0, scale_y=1.0)
    if np.longdouble != np.float64:
        ld_half = np.array([np.longdouble("0.5") + np.finfo(np.longdouble).eps], dtype=np.longdouble)
        with pytest.raises(ValueError, match="Unsupported or potentially lossy coordinate dtype"):
            sample_mask_pixel_centers(mask5, ld_half, np.array([0.0]), x0=0.0, y0=0.0, scale_x=1.0, scale_y=1.0)
        with pytest.raises(ValueError, match="Unsupported or potentially lossy coordinate dtype"):
            sample_mask_pixel_centers(mask5, np.array([0.0]), ld_half, x0=0.0, y0=0.0, scale_x=1.0, scale_y=1.0)

    # Exact rational nearest-pixel boundary & tie tests on both X and Y axes:
    # With mask columns/rows [0=False, 1=True, 2=False, 3=True], test just-below, exact tie (round-to-even), and just-above
    # at both 0.5 (even-below tie -> 0) and 1.5 (even-above tie -> 2) using sub-ULP origin shifts (-2^-55, 0, +2^-55).
    m_x = np.array([[False, True, False, True]], dtype=bool)
    m_y = m_x.T
    eps55 = 2.0**-55
    eps54 = 2.0**-54
    # X-axis: 0.5 boundary (above -> 1=True, exact tie -> 0=False, below -> 0=False)
    assert bool(sample_mask_pixel_centers(m_x, np.array([0.5]), np.array([0.0]), x0=-eps55, y0=0.0, scale_x=1.0, scale_y=1.0)[0, 0]) is True
    assert bool(sample_mask_pixel_centers(m_x, np.array([0.5]), np.array([0.0]), x0=0.0, y0=0.0, scale_x=1.0, scale_y=1.0)[0, 0]) is False
    assert bool(sample_mask_pixel_centers(m_x, np.array([0.5]), np.array([0.0]), x0=+eps55, y0=0.0, scale_x=1.0, scale_y=1.0)[0, 0]) is False
    # X-axis: 1.5 boundary (below -> 1=True, exact tie -> 2=False, above -> 2=False)
    assert bool(sample_mask_pixel_centers(m_x, np.array([1.5]), np.array([0.0]), x0=+eps54, y0=0.0, scale_x=1.0, scale_y=1.0)[0, 0]) is True
    assert bool(sample_mask_pixel_centers(m_x, np.array([1.5]), np.array([0.0]), x0=0.0, y0=0.0, scale_x=1.0, scale_y=1.0)[0, 0]) is False
    assert bool(sample_mask_pixel_centers(m_x, np.array([1.5]), np.array([0.0]), x0=-eps54, y0=0.0, scale_x=1.0, scale_y=1.0)[0, 0]) is False
    # Y-axis mirror: 0.5 and 1.5 boundaries
    assert bool(sample_mask_pixel_centers(m_y, np.array([0.0]), np.array([0.5]), x0=0.0, y0=-eps55, scale_x=1.0, scale_y=1.0)[0, 0]) is True
    assert bool(sample_mask_pixel_centers(m_y, np.array([0.0]), np.array([0.5]), x0=0.0, y0=0.0, scale_x=1.0, scale_y=1.0)[0, 0]) is False
    assert bool(sample_mask_pixel_centers(m_y, np.array([0.0]), np.array([0.5]), x0=0.0, y0=+eps55, scale_x=1.0, scale_y=1.0)[0, 0]) is False
    assert bool(sample_mask_pixel_centers(m_y, np.array([0.0]), np.array([1.5]), x0=0.0, y0=+eps54, scale_x=1.0, scale_y=1.0)[0, 0]) is True
    assert bool(sample_mask_pixel_centers(m_y, np.array([0.0]), np.array([1.5]), x0=0.0, y0=0.0, scale_x=1.0, scale_y=1.0)[0, 0]) is False
    assert bool(sample_mask_pixel_centers(m_y, np.array([0.0]), np.array([1.5]), x0=0.0, y0=-eps54, scale_x=1.0, scale_y=1.0)[0, 0]) is False

    # Non-binary decimal OME-Zarr transform preserved end-to-end as exact Fraction through mask sampling:
    # origin=0.7, scale=4.6, exact integer coord=3.0 => exact index (3 - 0.7)/4.6 = 0.5 -> round-to-even 0 (False),
    # whereas float64 origin/scale rounds above 0.5 and misindexes 1 (True). Also test just-above (3.0 + 2^-50 -> 1=True)
    # and exact 1.5 tie (origin=0.6, scale=4.6, exact dyadic coord=7.5 => index 1.5 -> round-to-even 2=False) on both X and Y!
    dec_tf_root = tmp_path / "dec_tf_mask.zarr"
    dec_tf_root.mkdir()
    (dec_tf_root / ".zattrs").write_text(
        '{"multiscales": [{"datasets": ['
        '{"path": "0", "coordinateTransformations": [{"type": "scale", "scale": [1, 1, 1]}]},'
        '{"path": "2", "coordinateTransformations": [{"type": "scale", "scale": [4, 4.6, 4.6]}, {"type": "translation", "translation": [0, 0.7, 0.7]}]}'
        ']}]}'
    )
    (_, sy_dec, sx_dec), (_, ty_dec, tx_dec) = load_ome_zarr_level_transform_exact(dec_tf_root, "2", ref_level_path="0")
    assert bool(sample_mask_pixel_centers(m_x, np.array([3.0]), np.array([0.7]), x0=tx_dec, y0=ty_dec, scale_x=sx_dec, scale_y=sy_dec)[0, 0]) is False
    assert bool(sample_mask_pixel_centers(m_x, np.array([3.0 + 2.0**-50]), np.array([0.7]), x0=tx_dec, y0=ty_dec, scale_x=sx_dec, scale_y=sy_dec)[0, 0]) is True
    assert bool(sample_mask_pixel_centers(m_y, np.array([0.7]), np.array([3.0]), x0=tx_dec, y0=ty_dec, scale_x=sx_dec, scale_y=sy_dec)[0, 0]) is False
    assert bool(sample_mask_pixel_centers(m_y, np.array([0.7]), np.array([3.0 + 2.0**-50]), x0=tx_dec, y0=ty_dec, scale_x=sx_dec, scale_y=sy_dec)[0, 0]) is True
    assert bool(sample_mask_pixel_centers(m_x, np.array([7.5]), np.array([0.6]), x0=Fraction(6, 10), y0=Fraction(6, 10), scale_x=sx_dec, scale_y=sy_dec)[0, 0]) is False
    assert bool(sample_mask_pixel_centers(m_y, np.array([0.6]), np.array([7.5]), x0=Fraction(6, 10), y0=Fraction(6, 10), scale_x=sx_dec, scale_y=sy_dec)[0, 0]) is False

    # Uniform rational grid mask sampling preserves exact half-pixel ties regardless of decimal origin (e.g. origin=0.3, scale=1, crop=[0,2), n=3):
    # midpoint index is exact Fraction(1, 2) -> round-to-even 0 (False) on BOTH Y and X axes (immune to float64 rounding of 0.8).
    m_2x2_x = np.array([[False, True], [False, True]], dtype=bool)
    m_2x2_y = np.array([[False, False], [True, True]], dtype=bool)
    ys_03, xs_03, *_ = build_xy_eval_grid(0, 2, 0, 2, sy=Fraction(1, 1), sx=Fraction(1, 1), ty=Fraction(3, 10), tx=Fraction(3, 10), n_y=3, n_x=3)
    assert ys_03.shape == (3,) and xs_03.shape == (3,)
    samp_u_x = sample_mask_uniform_grid(m_2x2_x, n_y=3, n_x=3)
    samp_u_y = sample_mask_uniform_grid(m_2x2_y, n_y=3, n_x=3)
    assert samp_u_x[1, :].tolist() == [False, False, True]
    assert samp_u_y[:, 1].tolist() == [False, False, True]

    # Exact-only Plate 2 transform flow: exact relative transform (e.g. scale_rel=100000000000.000005 on Y/X)
    # loads via load_ome_zarr_level_transform_exact without invoking the stricter float64 wrapper,
    # resolves Z, builds XY grid, computes extent, and samples uniform mask cleanly.
    ex_only_root = tmp_path / "exact_only_p2.zarr"
    ex_only_root.mkdir()
    (ex_only_root / ".zattrs").write_text(
        '{"multiscales": [{"datasets": ['
        '{"path": "0", "coordinateTransformations": [{"type": "scale", "scale": [1, 1e-11, 1e-11]}]},'
        '{"path": "2", "coordinateTransformations": [{"type": "scale", "scale": [4, 1.00000000000000005, 1.00000000000000005]}]}'
        ']}]}'
    )
    (sz_o, sy_o, sx_o), (tz_o, ty_o, tx_o) = load_ome_zarr_level_transform_exact(ex_only_root, "2", ref_level_path="0")
    assert resolve_exact_level_z_index(40, sz_o, tz_o, depth_lvl=20) == 10
    ys_o, xs_o, *_ = build_xy_eval_grid(0, 2, 0, 2, sy=sy_o, sx=sx_o, ty=ty_o, tx=tx_o, n_y=3, n_x=3)
    assert ys_o.shape == (3,) and xs_o.shape == (3,)
    ext_o = pixel_center_extent(tx_o, tx_o + 2 * sx_o, ty_o, ty_o + 2 * sy_o, scale_x=sx_o, scale_y=sy_o)
    assert len(ext_o) == 4 and all(np.isfinite(ext_o))
    assert sample_mask_uniform_grid(m_2x2_x, n_y=3, n_x=3)[1, 1] is np.False_
    # pixel_center_extent must reject nonpositive scales and collapsed pixel centers despite positive span on both X and Y
    with pytest.raises(ValueError, match="scales must be positive"):
        pixel_center_extent(0.0, 10.0, 0.0, 10.0, scale_x=0.0, scale_y=1.0)
    with pytest.raises(ValueError, match="scales must be positive"):
        pixel_center_extent(0.0, 10.0, 0.0, 10.0, scale_x=1.0, scale_y=-1.0)
    with pytest.raises(ValueError, match="sub-pixel precision"):
        pixel_center_extent(1e16, 1e16 + 1002.0, 0.0, 10.0, scale_x=1.0, scale_y=1.0)
    with pytest.raises(ValueError, match="sub-pixel precision"):
        pixel_center_extent(0.0, 10.0, 1e16, 1e16 + 1002.0, scale_x=1.0, scale_y=1.0)

    # Duplicate JSON keys in .zattrs must be rejected explicitly (not silently overwritten)
    dup_key_root = tmp_path / "dup_key.zarr"
    dup_key_root.mkdir()
    (dup_key_root / ".zattrs").write_text(
        '{"multiscales": [{"datasets": ['
        '{"path": "0", "coordinateTransformations": [{"type": "scale", "scale": [1, 1, 1]}]},'
        '{"path": "2", "coordinateTransformations": [{"type": "scale", "scale": [8, 8, 8], "scale": [4, 4, 4]}]}'
        ']}]}'
    )
    with pytest.raises(ValueError, match="Duplicate JSON key"):
        load_ome_zarr_level_transform(dup_key_root, "2", ref_level_path="0")

    # Valid invertible multiscale-level coordinateTransformations (global scale + translation) compose cleanly
    ms_tf_root = tmp_path / "ms_tf.zarr"
    ms_tf_root.mkdir()
    (ms_tf_root / ".zattrs").write_text(
        json.dumps(
            {
                "multiscales": [
                    {
                        "axes": [{"name": "z"}, {"name": "y"}, {"name": "x"}],
                        "coordinateTransformations": [
                            {"type": "scale", "scale": [10.0, 10.0, 10.0]},
                            {"type": "translation", "translation": [5.0, 6.0, 7.0]},
                        ],
                        "datasets": [
                            {"path": "0", "coordinateTransformations": [{"type": "scale", "scale": [1.0, 1.0, 1.0]}]},
                            {
                                "path": "2",
                                "coordinateTransformations": [
                                    {"type": "scale", "scale": [4.0, 4.0, 4.0]},
                                    {"type": "translation", "translation": [2.0, 3.0, 4.0]},
                                ],
                            },
                        ],
                    }
                ]
            }
        )
    )
    assert load_ome_zarr_level_transform(ms_tf_root, "2", ref_level_path="0") == ((4.0, 4.0, 4.0), (2.0, 3.0, 4.0))

    # Non-finite scale / translation must be rejected
    bad_root = tmp_path / "bad.zarr"
    bad_root.mkdir()
    (bad_root / ".zattrs").write_text(
        json.dumps(
            {
                "multiscales": [
                    {
                        "datasets": [
                            {"path": "0", "coordinateTransformations": [{"type": "scale", "scale": [1.0, 1.0, 1.0]}]},
                            {"path": "2", "coordinateTransformations": [{"type": "scale", "scale": [4.0, float("nan"), 4.0]}]},
                        ]
                    }
                ]
            }
        )
    )
    with pytest.raises(ValueError, match="Invalid OME-Zarr scale"):
        load_ome_zarr_level_transform(bad_root, "2", ref_level_path="0")

    # Negative regression cases: missing scale, unsupported transform, post-translation scale, wrong axis order, split multiscales
    for idx, (doc, pattern) in enumerate(
        [
            (
                {
                    "multiscales": [
                        {
                            "datasets": [
                                {"path": "0", "coordinateTransformations": [{"type": "translation", "translation": [0, 0, 0]}]},
                                {"path": "2", "coordinateTransformations": [{"type": "scale", "scale": [4, 4, 4]}]},
                            ]
                        }
                    ]
                },
                "Missing explicit scale",
            ),
            (
                {
                    "multiscales": [
                        {
                            "datasets": [
                                {"path": "0", "coordinateTransformations": [{"type": "scale", "scale": [1, 1, 1]}]},
                                {
                                    "path": "2",
                                    "coordinateTransformations": [
                                        {"type": "scale", "scale": [4, 4, 4]},
                                        {"type": "affine", "affine": [[1, 0], [0, 1]]},
                                    ],
                                },
                            ]
                        }
                    ]
                },
                "Unsupported OME-Zarr coordinateTransformation",
            ),
            (
                {
                    "multiscales": [
                        {
                            "datasets": [
                                {"path": "0", "coordinateTransformations": [{"type": "scale", "scale": [1, 1, 1]}]},
                                {
                                    "path": "2",
                                    "coordinateTransformations": [
                                        {"type": "translation", "translation": [1, 2, 3]},
                                        {"type": "scale", "scale": [4, 4, 4]},
                                    ],
                                },
                            ]
                        }
                    ]
                },
                "Ambiguous transform sequence",
            ),
            (
                {
                    "multiscales": [
                        {
                            "axes": [{"name": "x"}, {"name": "y"}, {"name": "z"}],
                            "datasets": [
                                {"path": "0", "coordinateTransformations": [{"type": "scale", "scale": [1, 1, 1]}]},
                                {"path": "2", "coordinateTransformations": [{"type": "scale", "scale": [4, 4, 4]}]},
                            ],
                        }
                    ]
                },
                "Expected ZYX axis ordering",
            ),
            (
                {
                    "multiscales": [
                        {"datasets": [{"path": "0", "coordinateTransformations": [{"type": "scale", "scale": [1, 1, 1]}]}]},
                        {"datasets": [{"path": "2", "coordinateTransformations": [{"type": "scale", "scale": [4, 4, 4]}]}]},
                    ]
                },
                "Expected exactly 1 multiscale",
            ),
            (
                {
                    "multiscales": [
                        {
                            "datasets": [
                                {"path": "0", "coordinateTransformations": [{"type": "scale", "scale": [True, 1, 1]}]},
                                {"path": "2", "coordinateTransformations": [{"type": "scale", "scale": [4, 4, 4]}]},
                            ]
                        }
                    ]
                },
                "Invalid OME-Zarr scale element type",
            ),
            (
                {
                    "multiscales": [
                        {
                            "datasets": [
                                {"path": "0", "coordinateTransformations": [{"type": "scale", "scale": [1, 1, 1]}]},
                                {"path": "2", "coordinateTransformations": [{"type": "scale", "scale": ["4", 4, 4]}]},
                            ]
                        }
                    ]
                },
                "Invalid OME-Zarr scale element type",
            ),
            (
                {
                    "multiscales": [
                        {
                            "datasets": [
                                {"path": 0, "coordinateTransformations": [{"type": "scale", "scale": [1, 1, 1]}]},
                                {"path": "2", "coordinateTransformations": [{"type": "scale", "scale": [4, 4, 4]}]},
                            ]
                        }
                    ]
                },
                "Dataset path must be a non-empty string",
            ),
            (
                {
                    "multiscales": [
                        {
                            "axes": "zyx",
                            "datasets": [
                                {"path": "0", "coordinateTransformations": [{"type": "scale", "scale": [1, 1, 1]}]},
                                {"path": "2", "coordinateTransformations": [{"type": "scale", "scale": [4, 4, 4]}]},
                            ],
                        }
                    ]
                },
                "OME-Zarr axes must be a JSON array",
            ),
            (
                {
                    "multiscales": [
                        {
                            "datasets": [
                                {"path": "0", "coordinateTransformations": [{"type": "scale", "scale": [2.0**-996, 1, 1]}]},
                                {"path": "2", "coordinateTransformations": [{"type": "scale", "scale": [2**996, 4, 4]}]},
                            ]
                        }
                    ]
                },
                "Composed relative scale overflowed/underflowed",
            ),
            (
                {
                    "multiscales": [
                        {
                            "datasets": [
                                {"path": "0", "coordinateTransformations": [{"type": "scale", "scale": [2**996, 1, 1]}]},
                                {"path": "2", "coordinateTransformations": [{"type": "scale", "scale": [2.0**-996, 4, 4]}]},
                            ]
                        }
                    ]
                },
                "Composed relative scale overflowed/underflowed",
            ),
            (
                {
                    "multiscales": [
                        {
                            "datasets": [
                                {
                                    "path": "0",
                                    "coordinateTransformations": [
                                        {"type": "scale", "scale": [2.0**-996, 1, 1]},
                                        {"type": "translation", "translation": [-(2**996), 0, 0]},
                                    ],
                                },
                                {
                                    "path": "2",
                                    "coordinateTransformations": [
                                        {"type": "scale", "scale": [2.0**-995, 4, 4]},
                                        {"type": "translation", "translation": [2**996, 0, 0]},
                                    ],
                                },
                            ]
                        }
                    ]
                },
                "Composed relative translation is non-finite",
            ),
            (
                {
                    "multiscales": [
                        {
                            "axes": None,
                            "datasets": [
                                {"path": "0", "coordinateTransformations": [{"type": "scale", "scale": [1, 1, 1]}]},
                                {"path": "2", "coordinateTransformations": [{"type": "scale", "scale": [4, 4, 4]}]},
                            ],
                        }
                    ]
                },
                "OME-Zarr axes must be a JSON array",
            ),
            (
                {
                    "multiscales": [
                        {
                            "coordinateTransformations": None,
                            "datasets": [
                                {"path": "0", "coordinateTransformations": [{"type": "scale", "scale": [1, 1, 1]}]},
                                {"path": "2", "coordinateTransformations": [{"type": "scale", "scale": [4, 4, 4]}]},
                            ],
                        }
                    ]
                },
                "Invalid or missing coordinateTransformations",
            ),
            (
                {
                    "multiscales": [
                        {
                            "coordinateTransformations": [{"type": "scale", "scale": [0, 1, 1]}],
                            "datasets": [
                                {"path": "0", "coordinateTransformations": [{"type": "scale", "scale": [1, 1, 1]}]},
                                {"path": "2", "coordinateTransformations": [{"type": "scale", "scale": [4, 4, 4]}]},
                            ],
                        }
                    ]
                },
                "Invalid OME-Zarr scale value",
            ),
            (
                {
                    "multiscales": [
                        {
                            "coordinateTransformations": [{"type": "affine", "affine": [[1, 0], [0, 1]]}],
                            "datasets": [
                                {"path": "0", "coordinateTransformations": [{"type": "scale", "scale": [1, 1, 1]}]},
                                {"path": "2", "coordinateTransformations": [{"type": "scale", "scale": [4, 4, 4]}]},
                            ],
                        }
                    ]
                },
                "Unsupported OME-Zarr coordinateTransformation",
            ),
            (
                {
                    "multiscales": [
                        {
                            "coordinateTransformations": [{"type": "scale", "scale": [2**996, 1, 1]}],
                            "datasets": [
                                {"path": "0", "coordinateTransformations": [{"type": "scale", "scale": [2**64, 1, 1]}]},
                                {"path": "2", "coordinateTransformations": [{"type": "scale", "scale": [2**66, 4, 4]}]},
                            ],
                        }
                    ]
                },
                "Composed physical scale overflowed/underflowed",
            ),
            (
                {
                    "multiscales": [
                        {
                            "axes": [
                                {"name": "z", "type": "time"},
                                {"name": "y", "type": "space"},
                                {"name": "x", "type": "space"},
                            ],
                            "datasets": [
                                {"path": "0", "coordinateTransformations": [{"type": "scale", "scale": [1, 1, 1]}]},
                                {"path": "2", "coordinateTransformations": [{"type": "scale", "scale": [4, 4, 4]}]},
                            ],
                        }
                    ]
                },
                "Expected spatial OME-Zarr axis type",
            ),
            (
                {
                    "multiscales": [
                        {
                            "axes": [
                                {"name": "z", "type": None},
                                {"name": "y", "type": "space"},
                                {"name": "x", "type": "space"},
                            ],
                            "datasets": [
                                {"path": "0", "coordinateTransformations": [{"type": "scale", "scale": [1, 1, 1]}]},
                                {"path": "2", "coordinateTransformations": [{"type": "scale", "scale": [4, 4, 4]}]},
                            ],
                        }
                    ]
                },
                "Expected spatial OME-Zarr axis type",
            ),
            (
                {
                    "multiscales": [
                        {
                            "datasets": [
                                {
                                    "path": "0",
                                    "coordinateTransformations": [
                                        {"type": "scale", "scale": [1, 1, 1]},
                                        {"type": "translation", "translation": [9007199254740992, 0, 0]},
                                    ],
                                },
                                {
                                    "path": "2",
                                    "coordinateTransformations": [
                                        {"type": "scale", "scale": [1, 1, 1]},
                                        {"type": "translation", "translation": [9007199254740993, 0, 0]},
                                    ],
                                },
                            ]
                        }
                    ]
                },
                "loses float64 precision",
            ),
            (
                {
                    "multiscales": [
                        {
                            "datasets": [
                                {"path": "0", "coordinateTransformations": [{"type": "scale", "scale": [1, 1, 1]}]},
                                {
                                    "path": "2",
                                    "coordinateTransformations": [
                                        {"type": "scale", "scale": [4, 4, 4]},
                                        {"type": "translation", "translation": [10**400, 0, 0]},
                                    ],
                                },
                            ]
                        }
                    ]
                },
                "exceeds float64 exponent range",
            ),
        ]
    ):
        case_dir = tmp_path / f"neg_{idx}.zarr"
        case_dir.mkdir()
        (case_dir / ".zattrs").write_text(json.dumps(doc))
        with pytest.raises(ValueError, match=pattern):
            load_ome_zarr_level_transform(case_dir, "2", ref_level_path="0")


def test_import_does_not_block_apex_globally_and_scoped_guard_restores():
    import importlib
    import scripts.generate_v4_real_data_showcase as mod

    had_before = "apex" in sys.modules
    prev_val = sys.modules.get("apex")
    sys.modules.pop("apex", None)
    try:
        importlib.reload(mod)
        assert "apex" not in sys.modules
        with _scoped_disable_apex():
            assert sys.modules["apex"] is None
        assert "apex" not in sys.modules
    finally:
        if had_before:
            sys.modules["apex"] = prev_val  # type: ignore[assignment]


def test_build_plate2_multiscroll_preserves_exact_transforms_and_trace_boundaries(tmp_path: Path, monkeypatch):
    import types
    import scripts.generate_v4_real_data_showcase as mod
    import vesuvius_windsync.field as field_mod
    import vesuvius_windsync.io as io_mod

    # Direct exact Fraction trace-boundary checks on both X and Y axes:
    # With scale=4, translation=6.0000000000000001 and crop [0, 2), exact bounds are
    # [4.0000000000000001, 12.0000000000000001): x=4.0 MUST be excluded and x=12.0 MUST be included.
    from decimal import Decimal
    from fractions import Fraction

    tx_edge = Fraction(Decimal("6.0000000000000001"))
    sx_edge = Fraction(4, 1)
    lo_ex = tx_edge - sx_edge / 2
    hi_ex = tx_edge + 2 * sx_edge - sx_edge / 2
    x_traces = [(np.array([4.0]), np.array([8.0]), "at_lo_x"), (np.array([12.0]), np.array([8.0]), "at_hi_x")]
    vis_x = filter_in_frame_traces(x_traces, lo_ex, hi_ex, Fraction(0, 1), Fraction(20, 1))
    assert [name for _, _, name in vis_x] == ["at_hi_x"]
    y_traces = [(np.array([8.0]), np.array([4.0]), "at_lo_y"), (np.array([8.0]), np.array([12.0]), "at_hi_y")]
    vis_y = filter_in_frame_traces(y_traces, Fraction(0, 1), Fraction(20, 1), lo_ex, hi_ex)
    assert [name for _, _, name in vis_y] == ["at_hi_y"]

    # Real builder-level invocation of build_plate2_multiscroll with lightweight stubs (no zarr/tifffile required):
    # verifies (1) load_ome_zarr_level_transform (stricter float wrapper) is NEVER invoked,
    # (2) exact Fraction boundary filtering holds on BOTH PHerc0139 (X boundary) and PHerc0800 (Y boundary),
    # and (3) output PNG is rendered cleanly.
    work = tmp_path / "work"
    for arm in ("pure_raw_s1", "pure_v4_s1"):
        pdir = work / "out/v4_ab_0332" / arm / "surface_ink"
        (pdir / "ink").mkdir(parents=True)
        (pdir / "ink_metrics/predictions").mkdir(parents=True)
        Image.fromarray(np.full((64, 128), 120, dtype=np.uint8)).save(pdir / "papyrus_9_6um_crop.png")
        Image.fromarray(np.full((64, 128), 140, dtype=np.uint8)).save(pdir / "ink/w016-036_flat.000.jpg")
        Image.fromarray(np.zeros((64, 128), dtype=np.uint8)).save(pdir / "ink_metrics/predictions/w016-036_flat_mask.000.png")

    # PHerc0139 tests X boundary (sx=4, tx=6.0000000000000001); PHerc0800 tests Y boundary (sy=4, ty=6.0000000000000001).
    zattrs_by_scroll = {
        "PHerc0139": (
            '{"multiscales": [{"datasets": ['
            '{"path": "0", "coordinateTransformations": [{"type": "scale", "scale": [1, 1, 1]}]},'
            '{"path": "2", "coordinateTransformations": [{"type": "scale", "scale": [4, 4, 4]}, {"type": "translation", "translation": [0, 0, 6.0000000000000001]}]}'
            ']}]}'
        ),
        "PHerc0800": (
            '{"multiscales": [{"datasets": ['
            '{"path": "0", "coordinateTransformations": [{"type": "scale", "scale": [1, 1, 1]}]},'
            '{"path": "2", "coordinateTransformations": [{"type": "scale", "scale": [4, 4, 4]}, {"type": "translation", "translation": [0, 6.0000000000000001, 0]}]}'
            ']}]}'
        ),
    }
    for scroll, ztxt in zattrs_by_scroll.items():
        vroot = work / f"data/v3_unseen/{scroll}/vol.zarr"
        vroot.mkdir(parents=True)
        (vroot / ".zattrs").write_text(ztxt)
        (work / f"data/v3_unseen/{scroll}/segments").mkdir(parents=True)

    class _FakeZarrLevel:
        shape = (4000, 2, 2)

        def __getitem__(self, idx: int) -> np.ndarray:
            return np.full((2, 2), 200, dtype=np.uint8)

    fake_zarr = types.ModuleType("zarr")
    fake_zarr.open = lambda path, mode="r": _FakeZarrLevel()  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "zarr", fake_zarr)

    class _FakeField:
        def evaluate(self, pts, _umb):
            w = 1.0 + 0.05 * pts[:, 1] + 0.05 * pts[:, 2]
            return w, w, np.zeros_like(w)

    monkeypatch.setattr(field_mod.WindingField, "load", staticmethod(lambda _p: _FakeField()))
    monkeypatch.setattr(io_mod, "load_umbilicus", lambda _p: (lambda z: np.array([8.0, 8.0], dtype=np.float64)))
    monkeypatch.setattr(mod, "umb_yx", lambda _u, _z: (8.0, 8.0))
    monkeypatch.setattr(
        mod,
        "load_ome_zarr_level_transform",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("build_plate2_multiscroll must not call float transform wrapper")),
    )

    seen_expected_counts: list[int | None] = []
    seen_expected_names: list[tuple[str, ...] | None] = []

    def _fake_load_traces(
        seg_dir: Path,
        _z: float,
        z_tol: float = 18.0,
        *,
        expected_seg_count: int | None = None,
        expected_seg_names=None,
        **_kw,
    ):
        seen_expected_counts.append(expected_seg_count)
        seen_expected_names.append(None if expected_seg_names is None else tuple(expected_seg_names))
        if "PHerc0139" in str(seg_dir):
            return [(np.array([4.0]), np.array([2.0]), "p0139_lo_out"), (np.array([12.0]), np.array([2.0]), "p0139_hi_in")]
        return [(np.array([2.0]), np.array([4.0]), "p0800_lo_out"), (np.array([2.0]), np.array([12.0]), "p0800_hi_in")]

    monkeypatch.setattr(mod, "load_tifxyz_slice_traces", _fake_load_traces)

    seen_filtered: list[list[str]] = []
    orig_filter = mod.filter_in_frame_traces

    def _spy_filter(traces, x0, x1, y0, y1):
        res = orig_filter(traces, x0, x1, y0, y1)
        seen_filtered.append([name for _, _, name in res])
        return res

    monkeypatch.setattr(mod, "filter_in_frame_traces", _spy_filter)

    out_png = tmp_path / "plate2_test.png"
    mod.build_plate2_multiscroll(work, REPO_ROOT / "results/v4", REPO_ROOT / "results", out_png)
    assert out_png.exists() and out_png.stat().st_size > 10_000
    assert seen_expected_counts == [16, 6]
    assert seen_expected_names == [mod.PUBLIC_TIFXYZ_MANIFEST["PHerc0139"], mod.PUBLIC_TIFXYZ_MANIFEST["PHerc0800"]]
    assert seen_filtered == [["p0139_hi_in"], ["p0800_hi_in"]]

    # Count-label regression checks: legends report annotation collections / ref segs, never unverified "sheets"
    sw_lbl = format_same_windings_legend_label(30.0, 635, 23)
    assert sw_lbl == "same_windings (|Δz|≤30, in-frame: 635 pts, 23 collections)"
    assert "sheet" not in sw_lbl.lower()
    seg_lbl = format_ref_segments_legend_label(18.0, 16)
    assert seg_lbl == "Public ref .tifxyz (|Δz|≤18: 16 ref segs)"
    assert "sheet" not in seg_lbl.lower()
