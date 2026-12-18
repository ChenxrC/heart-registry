import numpy as np

from heart_registry.paired_demo import run_demo


def test_synthetic_paired_demo():
    result = run_demo()
    assert result["synthetic"]
    np.testing.assert_allclose(
        result["fitted_translation_lps_mm"], result["expected_translation_lps_mm"], atol=0.24
    )
    assert result["max_ray_gap_mm"] < 1e-8
    assert result["max_centerline_error_mm"] < 1e-7
    assert result["native_frames"] == 5
    assert result["interpolated_samples_including_endpoints"] == 33
