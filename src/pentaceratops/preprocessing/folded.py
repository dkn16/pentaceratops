"""Full-orbit folding with the same observation operator for data and models."""
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from scipy.linalg import solve

from ..experimental.folded_joint import full_orbit_fold, FoldedJointFourierAdapter
from ..likelihoods.joint_fourier import GaussianBlock, observed_covariance
from .joint_fourier import save_block, load_block
from .folded_covariance import WeightedFold, check_fold, NOISE_MODELS


def load_folded_real(prepared_path, posterior_path, *, primary_only=False):
    """Load the paired HZ preparation and conditional-FGP posterior caches.

    Preserve the adopted per-panel median measurement errors and the common
    coefficient ordering of the cross-panel covariance factor. Primary-only
    mode requires a cache explicitly prepared without secondary observations.
    """
    from ..experimental.covariance import load_inputs
    from ..experimental.primary_v2 import load_primary_inputs
    row = dict(prepared_path=prepared_path, folded_path=posterior_path)
    loader = load_primary_inputs if primary_only else load_inputs
    return loader(row, "")


@dataclass
class FoldedFourierData:
    """An observed 2P fold and its native exposure-to-bin map.

    The native times are retained because a bin-center model does not generally
    equal the mean of the contributing exposure-integrated models.
    """
    block: GaussianBlock
    native_time: np.ndarray
    bin_index: np.ndarray
    weights: np.ndarray
    period: float
    epoch: float
    noise_model: str = "sum_s A_s C_s A_s.T"   # how the block's noise matrix was obtained (saved in fold.json)

    def adapter(self, *, mission, filt=None, parity="profile", nsamples=7):
        return FoldedJointFourierAdapter(
            self.block, self.native_time, self.bin_index, self.weights,
            self.period, self.epoch, mission=mission, filt=filt,
            parity=parity, nsamples=nsamples,
        )

    def save(self, directory):
        """Save precision separately so scenario workers can memory-map it."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=False)
        save_block(self.block, directory / "block")
        np.savez_compressed(directory / "fold_map.npz", native_time=self.native_time,
                            bin_index=self.bin_index, weights=self.weights)
        (directory / "fold.json").write_text(json.dumps({
            "schema_version": 1, "period": float(self.period), "epoch": float(self.epoch),
            "fold_period": 2 * float(self.period), "local_windows": False,
            "model": "fold native exposure predictions with the data weights",
            "covariance": str(self.noise_model),
        }, indent=2) + "\n")

    @classmethod
    def load(cls, directory, *, mmap_mode="r"):
        directory = Path(directory)
        metadata = json.loads((directory / "fold.json").read_text())
        if metadata["schema_version"] != 1:
            raise ValueError("Unsupported folded-input schema")
        with np.load(directory / "fold_map.npz", allow_pickle=False) as arrays:
            return cls(load_block(directory / "block", mmap_mode=mmap_mode),
                       arrays["native_time"].copy(), arrays["bin_index"].copy(),
                       arrays["weights"].copy(), metadata["period"], metadata["epoch"],
                       metadata.get("covariance", "sum_s A_s C_s A_s.T"))


def prepare_folded_fourier(blocks, *, period, epoch, bin_days, spectra=None, fold="fast"):
    """Fold all observed phases at 2P, retaining gaps and alternating eclipses.

    Blocks describe independent sectors with one common exposure duration.
    Prefer the matching ``spectra`` returned by ``prepare_sector``: covariance
    is then propagated directly from each unchanged native PSD, as in the HZ
    production run. Without spectra, invert each block's positive-definite
    precision. Blocks with projected-out modes need the separate historical
    folded-covariance interface; a singular precision cannot be inverted here.

    White noise is already in the input covariance. This adds no noise floor,
    synthetic observations, eclipse windows, or discarded Fourier modes.

    fold="fast" (default) averages the observations of each bin with equal
    weights and uses the covariance of those averages. fold="accurate" weights
    them by the inverse noise covariance of their block, which keeps all the
    information of the unfolded observations for a model that is constant
    within a bin; see WeightedFold.
    """
    check_fold(fold)
    blocks = tuple(blocks)
    if not blocks or any(not isinstance(b, GaussianBlock) for b in blocks):
        raise ValueError("Require one or more GaussianBlock objects")
    if not np.allclose([b.exptime for b in blocks], blocks[0].exptime, rtol=1e-12, atol=0):
        raise ValueError("Folded models require a common native exposure duration")
    if spectra is not None:
        spectra = tuple(spectra)
        if len(spectra) != len(blocks):
            raise ValueError("Supply exactly one matching spectrum per block")
    native_time = np.concatenate([b.time for b in blocks])
    native_flux = np.concatenate([b.flux for b in blocks])
    operator, centers, bins, weights = full_orbit_fold(native_time, period, epoch, bin_days)
    covariance = np.zeros((len(centers), len(centers))) if fold == "fast" else None
    weighted = WeightedFold(len(centers)) if fold == "accurate" else None
    start = 0
    for index, block in enumerate(blocks):
        stop = start + len(block.time)
        ids, w = bins[start:stop], weights[start:stop]
        if spectra is None:
            native_cov = solve(block.precision, np.eye(len(block.time)), assume_a="pos")
        else:
            spectrum = spectra[index]
            grid, mask = np.asarray(spectrum["time"]), np.asarray(spectrum["observed"])
            if (grid.ndim != 1 or len(grid) < 2 or mask.dtype != bool
                    or mask.shape != grid.shape or not np.isfinite(grid).all()
                    or np.diff(grid)[0] <= 0
                    or not np.allclose(np.diff(grid), np.diff(grid)[0], rtol=1e-8, atol=1e-10)):
                raise ValueError("Require a regular PSD grid and matching observed mask")
            if grid[mask].shape != block.time.shape or not np.allclose(
                    grid[mask], block.time, rtol=0, atol=1e-8):
                raise ValueError("Spectrum observations and block ordering differ")
            native_cov = observed_covariance(spectrum["total_fft_power"], len(grid),
                                             np.flatnonzero(mask))
        if fold == "accurate":
            weighted.add(native_cov, block.flux-1, ids)
            start = stop
            continue
        native_cov *= w[:, None] * w[None, :]
        if len(np.unique(ids)) == len(ids):
            covariance[np.ix_(ids, ids)] += native_cov
        else:
            np.add.at(covariance, (ids[:, None], ids[None, :]), native_cov)
        start = stop
    if fold == "accurate":
        block, weights = weighted.block(centers, blocks[0].exptime), weighted.weights
    else:
        flux = 1 + np.asarray(operator @ (native_flux - 1)).ravel()
        block = GaussianBlock.from_covariance(centers, flux, covariance, blocks[0].exptime)
    return FoldedFourierData(block, native_time, bins, weights, float(period), float(epoch), NOISE_MODELS[fold])


def folded_from_covariance(native_time, bin_index, flux, *, period, epoch, exptime,
                           covariance=None, precision=None, weights=None):
    """Marginalized-likelihood input from a supplied fold and its noise matrix.

    Use this when the noise model of the folded light curve was computed
    elsewhere, so no power spectrum is needed. Supply exactly one of

    - ``covariance``: the covariance of the folded flux, positive definite;
    - ``precision``: its inverse covariance, which may be singular (for example
      with the mean level of each sector marginalized; the likelihood then
      ignores a constant added to the model).

    Parameters
    ----------
    native_time : array, shape (n,)
        True time of every observed exposure, in the time system of ``epoch``.
    bin_index : int array, shape (n,)
        Folded bin of every exposure, 0 .. m-1. Every bin needs an exposure.
        The fold must be at twice the period, so that alternating eclipses
        fall in different bins.
    flux : array, shape (m,)
        Folded relative flux, with the out-of-transit level at 1.
    period, epoch : float
        Candidate period and a transit time [days].
    exptime : float
        Exposure duration [days], common to all exposures.
    covariance, precision : array, shape (m, m)
        Noise matrix of ``flux``, in relative-flux units.
    weights : array, shape (n,), optional
        Share of each exposure in its bin; they sum to one in every bin. The
        default is an equal share. A scenario's light curve is computed at
        every ``native_time`` and averaged into the bins with these weights
        before it is compared with ``flux``.

    Returns
    -------
    FoldedFourierData
        Accepted by ``evidence(..., likelihood="marginalized")`` and
        ``calc_probs_folded_fourier``; it can be saved and reloaded.
    """
    native_time, flux = np.asarray(native_time, float), np.asarray(flux, float)
    bin_index = np.asarray(bin_index)
    if (covariance is None) == (precision is None):
        raise ValueError("Supply exactly one of covariance and precision")
    m = flux.size if flux.ndim == 1 else 0
    if (native_time.ndim != 1 or not len(native_time) or not m or not np.isfinite(native_time).all()
            or bin_index.shape != native_time.shape or bin_index.dtype.kind not in "iu"
            or np.any(bin_index < 0) or np.any(bin_index >= m)
            or not np.isfinite([period, epoch]).all() or period <= 0):
        raise ValueError("Invalid native times, bin indices, period or epoch")
    counts = np.bincount(bin_index, minlength=m)
    if np.any(counts == 0):
        raise ValueError("Every folded bin needs at least one exposure; drop empty bins")
    if weights is None:
        weights = 1./counts[bin_index]
    else:
        weights = np.asarray(weights, float)
        if (weights.shape != native_time.shape or not np.isfinite(weights).all() or np.any(weights <= 0)
                or not np.allclose(np.bincount(bin_index, weights=weights, minlength=m), 1., atol=1e-12, rtol=0)):
            raise ValueError("Fold weights must be positive and sum to one in every bin")
    # Bin phase: weighted circular mean of the contributing exposures over the 2P cycle.
    angle = np.pi*(native_time-epoch)/period
    mean = np.arctan2(np.bincount(bin_index, weights=weights*np.sin(angle), minlength=m),
                      np.bincount(bin_index, weights=weights*np.cos(angle), minlength=m))
    spread = np.abs(np.angle(np.exp(1j*(angle-mean[bin_index]))))
    if spread.max() >= np.pi/4:
        raise ValueError("A bin holds exposures a quarter of the period or more from its mean phase; "
                         "fold at twice the period")
    centers = epoch + np.remainder(mean, 2*np.pi)*period/np.pi
    if covariance is not None:
        block, source = GaussianBlock.from_covariance(centers, flux, covariance, exptime), "supplied covariance"
    else:
        block, source = GaussianBlock.from_precision(centers, flux, precision, exptime), "supplied inverse covariance"
    return FoldedFourierData(block, native_time.copy(), np.ascontiguousarray(bin_index, dtype=np.int64),
                             np.ascontiguousarray(weights), float(period), float(epoch), source)
