"""Device selection and numerical compatibility of screened Poisson CG."""

import numpy as np
import pytest
import torch

from vesuvius_windsync import wsm_fusion as fusion


def test_cpu_poisson_matches_v42_words(monkeypatch):
    def unexpected_cuda_probe():
        pytest.fail("CPU must not query CUDA")

    monkeypatch.setattr(torch.cuda, "is_available", unexpected_cuda_probe)
    u = np.arange(8).reshape(2, 2, 2) / 3
    grad = np.arange(24).reshape(3, 2, 2, 2) / 5
    valid = np.ones_like(u, dtype=bool)
    valid[1, 0, 0] = False
    actual = fusion.screened_poisson_polish_chunk(
        u, grad, valid, device="cpu", step_zyx=(0.25, 0.5, 1.5), n_cg_iters=3,
    )
    # Frozen v4.2.0 float64 output after exactly three iterations.
    expected = np.array([
        -2.4896380265743603, 2.7017259202356816, -1.5389634127710778, 3.98122700184448,
        1.3333333333333333, 2.8884654941023866, -1.9110580481076065, 4.368241071270496,
    ])
    np.testing.assert_array_equal(actual.ravel().view(np.uint64), expected.view(np.uint64))


@pytest.mark.parametrize("arg, value", [("device", "gpu"), ("gpu_dtype", "float16")])
def test_bad_poisson_options_even_for_empty_support(arg, value):
    with pytest.raises(ValueError, match=f"poisson_{arg}"):
        fusion.WSMFusionConfig(**{f"poisson_{arg}": value})
    with pytest.raises(ValueError, match=f"poisson_{arg}"):
        fusion.screened_poisson_polish_chunk(
            np.zeros((1, 1, 1)), np.zeros((3, 1, 1, 1)), np.zeros((1, 1, 1)), **{arg: value}
        )


def test_cuda_required_even_on_small_chunks(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA"):
        fusion.screened_poisson_polish_chunk(
            np.ones((1, 2, 3)), np.zeros((3, 1, 2, 3)), np.ones((1, 2, 3)), device="cuda"
        )


def test_auto_device_threshold_and_fallback(monkeypatch):
    cfg = fusion.WSMFusionConfig()
    assert (cfg.poisson_device, cfg.poisson_gpu_dtype) == ("auto", "float32")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert not fusion._poisson_use_cuda("auto", 131_071)
    assert fusion._poisson_use_cuda("auto", 131_072)
    assert not fusion._poisson_use_cuda("cpu", 131_072)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert not fusion._poisson_use_cuda("auto", 131_072)


@pytest.mark.parametrize("dtype, atol", [("float32", 1e-5), ("float64", 1e-10)])
@pytest.mark.parametrize("shape, masked", [((1, 4, 7), False), ((5, 6, 7), True)])
def test_torch_stencil_matches_cpu(monkeypatch, dtype, atol, shape, masked):
    # Exercise the complete PyTorch branch on CPU-only CI by redirecting just
    # device placement. Run the same code on real CUDA when available.
    if not torch.cuda.is_available():
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch, "device", lambda name: "cpu")

    rng = np.random.default_rng(97)
    u = rng.normal(size=shape)
    grad = rng.normal(size=(3,) + shape)
    valid = rng.random(shape) > 0.1 if masked else np.ones(shape, dtype=bool)
    grad[:, ~valid] = np.nan
    options = dict(step_zyx=(0.25, 0.5, 1.5), screening_length_cells=3.0, tol=1e-7)
    cpu = fusion.screened_poisson_polish_chunk(u, grad, valid, device="cpu", **options)
    result = fusion.screened_poisson_polish_chunk(
        u, grad, valid, device="cuda", gpu_dtype=dtype, **options
    )
    np.testing.assert_allclose(result, cpu, atol=atol, rtol=0.0)
    np.testing.assert_array_equal(result[~valid], u[~valid])


def test_fusion_passes_device_and_gpu_dtype(monkeypatch):
    options = {}

    def record(u, grad, valid, **kwargs):
        options.update(kwargs)
        return u

    monkeypatch.setattr(fusion, "screened_poisson_polish_chunk", record)
    fusion.fuse_untwisted_chunk(
        [], [], [], lambda z: np.zeros((len(z), 2)), s_theta=1.0,
        chunk_origin_zyx=(0, 0, 0), chunk_shape_zyx=(1, 2, 3), step_zyx=(1, 1, 1),
        cfg=fusion.WSMFusionConfig(
            enable_screened_poisson=True, halo_cells=0, poisson_device="cuda", poisson_gpu_dtype="float64",
        ),
    )
    assert (options["device"], options["gpu_dtype"]) == ("cuda", "float64")
