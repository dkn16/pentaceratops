"""The unresolved-background prior is the natural log of the expected star count inside the allowed circle."""
import numpy as np
import pytest

from pentaceratops import priors
from pentaceratops.priors import background_count_lnprior, lnprior_background


def test_expected_count_inside_circle(monkeypatch):
    monkeypatch.delenv("PENTACERATOPS_BACKGROUND_PRIOR", raising=False)
    n, radius = 5000, 2.2
    expected = np.log((n / 0.1) * np.pi * (radius / 3600) ** 2)
    assert background_count_lnprior(n, radius) == pytest.approx(expected, rel=1e-13)
    # twice the radius holds four times the stars
    assert background_count_lnprior(n, 2 * radius) - background_count_lnprior(n, radius) == pytest.approx(np.log(4))
    assert np.isneginf(background_count_lnprior(n, 0.0))


def test_contrast_curve_uses_the_same_weight(monkeypatch):
    monkeypatch.delenv("PENTACERATOPS_BACKGROUND_PRIOR", raising=False)
    separations, contrasts = np.array([0.1, 0.5, 1.0, 2.2]), np.array([1.0, 3.0, 5.0, 7.0])
    delta_mags = np.array([2.0, 4.0, 6.0])
    limit = priors.separation_at_contrast(delta_mags, separations, contrasts)
    np.testing.assert_allclose(lnprior_background(800, delta_mags, separations, contrasts), background_count_lnprior(800, limit))


def test_legacy_switch_restores_the_inherited_expression(monkeypatch):
    monkeypatch.setenv("PENTACERATOPS_BACKGROUND_PRIOR", "legacy")
    n, radius = 5000, 2.2
    assert background_count_lnprior(n, radius) == pytest.approx(np.log10((n / 0.1) * (1 / 3600) ** 2 * radius**2), rel=1e-13)
    monkeypatch.setenv("PENTACERATOPS_BACKGROUND_PRIOR", "base10")
    with pytest.raises(ValueError):
        background_count_lnprior(n, radius)


def test_background_host_weight(monkeypatch):
    from pentaceratops.models.populations import BackgroundHost
    host = BackgroundHost.__new__(BackgroundHost)
    object.__setattr__(host, "delta_mag", np.array([-1.0, -3.0, 0.5]))
    object.__setattr__(host, "fractions", np.zeros(4000))
    object.__setattr__(host, "separations", None)
    object.__setattr__(host, "contrasts", None)
    monkeypatch.delenv("PENTACERATOPS_BACKGROUND_PRIOR", raising=False)
    weight = host.weight(np.array([0, 1, 2]), None, None, None)
    np.testing.assert_allclose(weight[:2], np.log((4000 / 0.1) * np.pi * (2.2 / 3600) ** 2))
    assert np.isneginf(weight[2])          # brighter than the target: excluded
    monkeypatch.setenv("PENTACERATOPS_BACKGROUND_PRIOR", "legacy")
    np.testing.assert_allclose(host.weight(np.array([0, 1]), None, None, None), np.log10((4000 / 0.1) * (2.2 / 3600) ** 2))
