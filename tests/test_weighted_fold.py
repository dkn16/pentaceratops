"""The accurate (inverse-covariance weighted) fold of the marginalized likelihood."""
import numpy as np
import pytest
from scipy.sparse import csr_matrix

from pentaceratops import prepare_folded_fourier
from pentaceratops.evidence import evidence
from pentaceratops.likelihoods.joint_fourier import GaussianBlock, JointFourierMetric, observed_covariance
from pentaceratops.preprocessing.evidence_inputs import candidate_folded_fourier
from pentaceratops.preprocessing.folded_covariance import NOISE_MODELS
from test_hz import observations
from test_prepared_command import prepared
from test_evidence_api import field


def folds():
    blocks, spectra, _ = observations()
    make = lambda fold: prepare_folded_fourier(blocks, spectra=spectra, period=2., epoch=.13, bin_days=.12, fold=fold)
    return blocks, make("fast"), make("accurate")


def test_accurate_fold_is_the_unfolded_likelihood_for_bin_constant_models():
    blocks, fast, accurate = folds()
    np.testing.assert_array_equal(accurate.bin_index, fast.bin_index)
    # The model is folded with each observation's own inverse variance, not with equal shares.
    diagonal = np.concatenate([np.diag(b.precision) for b in blocks])
    sums = np.bincount(accurate.bin_index, weights=diagonal)
    np.testing.assert_allclose(accurate.weights, diagonal/sums[accurate.bin_index], rtol=1e-9)
    np.testing.assert_allclose(np.bincount(accurate.bin_index, weights=accurate.weights), 1., atol=1e-12)
    assert np.abs(accurate.weights-fast.weights).max() > 1e-3
    assert fast.noise_model == NOISE_MODELS["fast"] and accurate.noise_model == NOISE_MODELS["accurate"]
    unfolded, folded = JointFourierMetric(blocks), JointFourierMetric([accurate.block])
    rng = np.random.default_rng(5)
    for _ in range(5):
        bins = 1-.01*rng.random(len(accurate.block.flux))*(rng.random(len(accurate.block.flux)) < .3)
        assert folded.gain(bins) == pytest.approx(unfolded.gain(bins[accurate.bin_index]), rel=1e-10, abs=1e-10)
    assert accurate.block.null_loglike == pytest.approx(unfolded.null_loglike, rel=1e-12)
    # The fold is the generalized least-squares estimate and its covariance.
    covariance = np.linalg.inv(accurate.block.precision)
    np.testing.assert_allclose(accurate.block.flux-1, covariance@accurate.block.projected_residual, atol=1e-13)
    np.testing.assert_allclose(accurate.block.sigma, np.sqrt(np.diag(covariance)), rtol=1e-10)


def test_fast_fold_never_has_more_information_than_the_accurate_fold():
    _, fast, accurate = folds()
    difference = np.asarray(accurate.block.precision)-np.asarray(fast.block.precision)
    scale = np.abs(np.asarray(accurate.block.precision)).max()
    assert np.linalg.eigvalsh(.5*(difference+difference.T)).min() > -1e-9*scale
    assert np.trace(difference) > 1e-3*np.trace(fast.block.precision)   # and it does lose some here


def test_folds_agree_with_one_observation_per_bin():
    n = 60
    t, power = np.arange(n)*.05, n*.1**2*(1+2/(1+np.arange(n//2+1))**2)
    mask = np.arange(n) % 5 != 0
    flux = 1+.001*np.cos(t[mask])
    block = GaussianBlock.from_covariance(t[mask], flux, observed_covariance(power, n, np.flatnonzero(mask)), .02)
    spectra = [dict(time=t, observed=mask, total_fft_power=power)]
    # One block shorter than the fold period: every observation has its own bin.
    fast, accurate = (prepare_folded_fourier([block], spectra=spectra, period=2., epoch=0., bin_days=.05, fold=fold)
                      for fold in ("fast", "accurate"))
    assert len(fast.block.flux) == mask.sum()
    np.testing.assert_allclose(accurate.block.precision, fast.block.precision, rtol=1e-8, atol=1e-8)
    np.testing.assert_allclose(accurate.block.flux, fast.block.flux, atol=1e-12)
    assert accurate.block.null_loglike == pytest.approx(fast.block.null_loglike, rel=1e-10)


def test_candidate_bundle_fold_option(monkeypatch, tmp_path):
    saved, _, _ = prepared(monkeypatch)
    fast, accurate = candidate_folded_fourier(saved), candidate_folded_fourier(saved, fold="accurate")
    np.testing.assert_array_equal(candidate_folded_fourier(saved, fold="fast").block.precision, fast.block.precision)
    sector = saved.output["segments"][0]
    obs, length = sector["observed"], len(sector["time"])
    scale = sector["scale"]/sector["center"]
    from pentaceratops.likelihoods.joint_fourier import total_fft_power
    dc = (sector["stellar_psd"][0]+length*sector["white_variance"])*scale**2
    power = total_fft_power(sector["stellar_psd"], sector["white_variance"], length, scale, dc_power=dc)
    precision = np.linalg.inv(observed_covariance(power, length, np.flatnonzero(obs)))
    s = csr_matrix((np.ones(obs.sum()), (accurate.bin_index, np.arange(obs.sum()))),
                   shape=(len(accurate.block.time), obs.sum()))
    expected = (s @ precision) @ s.T
    np.testing.assert_allclose(accurate.block.precision, expected, rtol=1e-9, atol=1e-9*np.abs(expected).max())
    np.testing.assert_allclose(accurate.block.projected_residual,
                               s @ (precision @ (sector["raw_flux"][obs]/sector["center"]-1)), rtol=1e-8, atol=1e-8)
    with pytest.raises(ValueError, match="fast"):
        candidate_folded_fourier(saved, fold="exact")
    host = field(tmp_path)
    options = dict(N=8, steps=1, nsamples=3, seed=307, posterior_samples=9, eb_eta=.1, scenarios=["TP", "EB"])
    results = evidence(saved, target=host, likelihood="marginalized", fold="accurate", **options)
    assert results.metadata["evidence_call"]["resolved_settings"]["fold"] == "accurate"
    assert results.metadata["covariance"] == NOISE_MODELS["accurate"]
    assert np.isfinite(results.output.lnBF).all()
    default = evidence(saved, target=host, likelihood="marginalized", **options)
    assert default.metadata["evidence_call"]["resolved_settings"]["fold"] == "fast"
    assert not np.array_equal(default.output.lnBF, results.output.lnBF)
    with pytest.raises(ValueError, match="already folded"):
        evidence(accurate, target=host, likelihood="marginalized", fold="accurate", **options)
    with pytest.raises(ValueError, match="Unknown settings"):
        evidence(saved, target=host, likelihood="subtracted", fold="accurate", **options)
