"""A fold and its noise matrix supplied directly to the marginalized likelihood."""
import numpy as np
import pytest

from pentaceratops import (FoldedFourierData, prepare_folded_fourier, folded_from_covariance,
                           calc_probs_folded_fourier)
from pentaceratops.likelihoods.joint_fourier import GaussianBlock, JointFourierMetric
from test_hz import observations, target


def reference():
    blocks, spectra, _ = observations()
    return prepare_folded_fourier(blocks, spectra=spectra, period=2., epoch=0., bin_days=.1)


def supplied(folded, **matrix):
    return folded_from_covariance(folded.native_time, folded.bin_index, folded.block.flux,
                                  period=folded.period, epoch=folded.epoch,
                                  exptime=folded.block.exptime, **matrix)


def models(n, count=5, seed=3):
    rng = np.random.default_rng(seed)
    out = 1-.01*rng.random((count, n))*(rng.random((count, n)) < .2)
    return out


def test_supplied_covariance_reproduces_the_spectrum_route(tmp_path):
    folded = reference()
    covariance = np.linalg.inv(folded.block.precision)
    covariance = .5*(covariance+covariance.T)
    for kind, built in (("supplied covariance", supplied(folded, covariance=covariance)),
                        ("supplied inverse covariance", supplied(folded, precision=np.array(folded.block.precision)))):
        old, new = JointFourierMetric([folded.block]), JointFourierMetric([built.block])
        for model in models(len(folded.block.flux)):
            assert new.gain(model) == pytest.approx(old.gain(model), rel=1e-9, abs=1e-9)
        assert built.block.null_loglike == pytest.approx(folded.block.null_loglike, rel=1e-9)
        np.testing.assert_allclose(built.block.sigma, folded.block.sigma, rtol=1e-8)
        np.testing.assert_array_equal(built.weights, folded.weights)
        # Bin times are mean phases; they lie within half a bin (0.05 d) of the regular fold's centres.
        shift = np.remainder(built.block.time-folded.block.time+folded.period, 2*folded.period)-folded.period
        assert np.abs(shift).max() <= .05+1e-9
        assert built.noise_model == kind
    directory = tmp_path/"fold"
    built.save(directory)
    loaded = FoldedFourierData.load(directory)
    assert loaded.noise_model == "supplied inverse covariance"
    np.testing.assert_array_equal(loaded.block.precision, built.block.precision)


def test_singular_precision_ignores_a_constant_and_matches_a_free_mean():
    folded = reference()
    q = np.array(folded.block.precision)
    one = np.ones(len(q))
    projected = q-np.outer(q@one, one@q)/(one@q@one)
    built = supplied(folded, precision=projected)
    metric = JointFourierMetric([built.block])
    assert np.abs(built.block.precision@one).max() < 1e-9*np.abs(q).max()
    # Reference: the same Gaussian with a very broad prior on a common offset.
    broad = GaussianBlock.from_covariance(folded.block.time, folded.block.flux,
                                          np.linalg.inv(q)+1e4*np.outer(one, one), folded.block.exptime)
    wide = JointFourierMetric([broad])
    base = models(len(q), count=1)[0]
    for model in models(len(q), seed=11):
        assert metric.gain(model+.37) == pytest.approx(metric.gain(model), abs=1e-7)
        assert metric.gain(model)-metric.gain(base) == pytest.approx(wide.gain(model)-wide.gain(base), rel=1e-5, abs=1e-7)
    assert np.isfinite(built.block.null_loglike) and np.all(built.block.sigma > 0)


def test_supplied_fold_runs_the_public_sampler_identically():
    folded = reference()
    built = supplied(folded, precision=np.array(folded.block.precision))
    settings = dict(N=8, steps=2, nsamples=3, seed=307, posterior_samples=11, eb_eta=.1,
                    scenarios=("TP", "EB"))
    old = calc_probs_folded_fourier(target(), folded, **settings)
    new = calc_probs_folded_fourier(target(), built, **settings)
    np.testing.assert_allclose(new.output.lnBF, old.output.lnBF, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(new.output.prob, old.output.prob, rtol=1e-9, atol=1e-12)


def test_invalid_supplied_folds_are_rejected():
    folded = reference()
    q = np.array(folded.block.precision)
    with pytest.raises(ValueError, match="exactly one"):
        supplied(folded)
    with pytest.raises(ValueError, match="exactly one"):
        supplied(folded, covariance=np.linalg.inv(q), precision=q)
    with pytest.raises(ValueError, match="positive semidefinite"):
        supplied(folded, precision=-q)
    with pytest.raises(ValueError, match="symmetric"):
        supplied(folded, precision=q+np.triu(q, 1))
    empty = np.zeros_like(q)
    empty[1:, 1:] = q[1:, 1:]
    with pytest.raises(ValueError, match="without information"):
        supplied(folded, precision=empty)
    arguments = dict(period=folded.period, epoch=folded.epoch, exptime=folded.block.exptime, precision=q)
    with pytest.raises(ValueError, match="at least one exposure"):
        folded_from_covariance(folded.native_time[folded.bin_index > 0], folded.bin_index[folded.bin_index > 0],
                               folded.block.flux, **arguments)
    with pytest.raises(ValueError, match="sum to one"):
        folded_from_covariance(folded.native_time, folded.bin_index, folded.block.flux,
                               weights=np.ones(len(folded.native_time)), **arguments)
    # Folding at the period puts both parities in one bin.
    merged = folded.bin_index % (len(q)//2)
    with pytest.raises(ValueError, match="twice the period"):
        folded_from_covariance(folded.native_time, merged, folded.block.flux[:len(q)//2],
                               period=folded.period, epoch=folded.epoch, exptime=folded.block.exptime,
                               precision=q[:len(q)//2, :len(q)//2])
