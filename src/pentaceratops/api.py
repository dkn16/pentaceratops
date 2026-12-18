"""Recorded compatibility API for the extracted research engine.

Public runs retain complete sampler records and explicit inference settings.
The uniform Fourier driver defaults to consistent shared covariance weights;
archived half-period weighting requires an explicit reproduction option.
"""

from contextlib import contextmanager
from functools import wraps
from functools import lru_cache
import hashlib
import inspect
from importlib.metadata import version
from pathlib import Path
import platform
import warnings

import numpy as np

from . import __version__
from .results import RunResult
from .sampling.records import callable_name, capture_sampling, snapshot


@lru_cache(maxsize=1)
def _source_fingerprint():
    root = Path(__file__).parent
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*.py")):
        digest.update(str(path.relative_to(root)).encode())
        digest.update(b"\0")
        digest.update(path.read_bytes())
    return digest.hexdigest()


@contextmanager
def _seeded(seed):
    if seed is None:
        yield
        return
    state = np.random.get_state()
    try:
        np.random.seed(seed)
        yield
    finally:
        np.random.set_state(state)


def run_evidence(function, *args, output_path=None, seed=None, metadata=None, **kwargs):
    """Call an engine function and retain all weighted sampler pools by default.

    ``output_path`` explicitly selects a scratch NPZ file; omitted means memory
    only. This does not increase equal-weight resampling counts (or consume extra
    random numbers). ``seed`` restores the caller's RNG state after the run.
    Parallel jobs must use separate processes, not threads.
    """
    if output_path is not None:
        RunResult.check_destination(output_path)
    details = dict(metadata or {})
    details.update(package_version=__version__, python=platform.python_version(),
                   numpy=np.__version__, seed=seed,
                   scipy=version("scipy"), source_sha256=_source_fingerprint(),
                   pytransit=version("pytransit"), meepmeep=version("meepmeep"),
                   numba=version("numba"),
                   function=callable_name(function))
    with _seeded(seed), capture_sampling() as records:
        output = function(*args, **kwargs)
    result = RunResult(snapshot(output), records, details)
    if output_path is not None:
        result.save(output_path)
    return result


def calc_probs_fourier(*args, output_path=None, seed=None, timing_policy="observed", **kwargs):
    """Return a RunResult containing the Fourier scenario table and full pools.

    Numerical arguments follow ``pentaceratops.fourier.calc_probs_fourier``.
    The default renders both eclipses on every full-period grid, without a
    duration-based timing cut. ``timing_policy="legacy"`` preserves the archived
    renderer and accepts its explicit max_anomaly_shift. weighting="consistent"
    uses a common full-period noise model and optimized sampler by default;
    archive reproduction also requires weighting="legacy". The resulting table
    has null-referenced lnBF and records both policies.
    """
    import inspect
    from contextlib import nullcontext
    from .likelihoods.observed_fourier import observed_fourier_engine
    from .fourier import calc_probs_fourier as calculate
    if output_path is not None:
        RunResult.check_destination(output_path)
    if timing_policy not in ("observed", "legacy"):
        raise ValueError("timing_policy must be observed or legacy")
    kwargs["timing_policy"] = timing_policy
    bound = inspect.signature(calculate).bind(*args, **kwargs)
    limit = bound.arguments.get("max_anomaly_shift")
    if timing_policy == "observed" and limit is not None:
        raise ValueError("An explicit timing cut requires timing_policy='legacy'")
    context = observed_fourier_engine() if timing_policy == "observed" else nullcontext()
    with context:
        result = run_evidence(calculate, *args, seed=seed,
                              metadata=dict(timing_policy=timing_policy, max_anomaly_shift=limit,
                                            weighting=kwargs.get("weighting", "consistent")), **kwargs)
    result.output.attrs["timing_policy"] = timing_policy
    result.output.attrs["max_anomaly_shift"] = limit
    if output_path is not None:
        result.save(output_path)
    return result


_ENGINES = ("auto", "optimized", "compatibility")


def _window_blockers(instance, a):
    """Reasons the optimized folded engine cannot take this calc_probs call."""
    reasons = []
    parity = [a.get(f"{kind}_{panel}") for panel in ("even", "odd") for kind in ("time", "flux", "err")]
    if any(value is None for value in parity):
        reasons.append("the even and odd windows (time, flux, error) are not all supplied")
    secondary = [a.get(f"{kind}_secondary") for kind in ("time", "flux", "err")]
    if any(value is None for value in secondary) and not all(value is None for value in secondary):
        reasons.append("the secondary window is incomplete")
    if a.get("P_orb") is None or np.ndim(a["P_orb"]) != 0:
        reasons.append("P_orb is not one fixed period")
    if a.get("contrast_curve_file") is not None:
        reasons.append("a contrast curve is supplied")
    if a.get("flatpriors"):
        reasons.append("flatpriors is set")
    if a.get("drop_scenario"):
        reasons.append("drop_scenario is set")
    if not a.get("assume_no_secondary_outside", True):
        reasons.append("assume_no_secondary_outside is disabled")
    if getattr(instance, "mission", None) not in ("TESS", "Kepler", "K2"):
        reasons.append("target.mission is not TESS, Kepler or K2")
    return reasons


def _target_class():
    from ._target import target
    signature = inspect.signature(target.calc_probs)

    class Target(target):
        """Catalog-backed target; construction can query services.

        ``calc_probs`` keeps the original signature. Given even and odd windows
        (and optionally a secondary window) it arranges them into the folded-real
        input and runs the optimized engine: aperture-frame models, the same-data
        flat null, and probabilities reported once. Calls that engine cannot take
        fall back to the extracted research dispatcher, which does not apply the
        frame/null corrections; ``engine`` selects either explicitly. Results and
        sampler pools are retained in ``last_run``.
        """

        @wraps(target.calc_probs)
        def calc_probs(self, *args, output_path=None, seed=None, engine="auto", eb_eta=1., **kwargs):
            if engine not in _ENGINES:
                raise ValueError("engine must be auto, optimized or compatibility")
            if output_path is not None:
                RunResult.check_destination(output_path)
            if engine != "compatibility":
                try:
                    bound = signature.bind(self, *args, **kwargs)
                except TypeError:
                    bound, reasons = None, ["the call does not match the calc_probs signature"]
                else:
                    bound.apply_defaults()
                    reasons = _window_blockers(self, bound.arguments)
                if not reasons:
                    return self._calc_probs_optimized(bound.arguments, output_path, seed, eb_eta)
                if engine == "optimized":
                    raise ValueError("The optimized engine cannot run this call: " + "; ".join(reasons))
            if eb_eta != 1:
                raise ValueError("eb_eta requires the optimized engine; the compatibility table is unweighted")
            return self._calc_probs_compatibility(args, kwargs, output_path, seed)

        def _calc_probs_optimized(self, a, output_path, seed, eb_eta):
            from . import hz
            molusc = a["molusc_file"]
            if a["use_stecomp"] and molusc is None:
                molusc = self.run_stecomp(star_age=a["stellar_age"], n_sim=a["stecomp_n_sim"],
                                          out_path=a["stecomp_out_path"])
            if getattr(self, "trilegal_fname", None) is None:  # Same download the original call makes.
                from .stellar import save_trilegal
                self.trilegal_fname = save_trilegal(self.trilegal_url, self.ID)
            data = hz.folded_real_from_windows(
                period=a["P_orb"], exptime=a["exptime"],
                **{f"{kind}_{panel}": a[f"{kind}_{panel}"] for panel in ("even", "odd", "secondary")
                   for kind in ("time", "flux", "err")})
            if seed is None:  # Follow the caller's global generator, as the original call does.
                seed = int(np.random.randint(0, 2**31 - 1))
            result = hz.calc_probs_folded_real(
                self, data, molusc_file=molusc, N=a["N"], steps=a["steps"], nsamples=a["nsamples"],
                seed=seed, posterior_samples=a["posterior_nsamples"], eb_eta=eb_eta,
                primary_only=not len(data["secondary_time"]), include_gp=False)
            result.output.attrs["engine"] = "optimized_folded_real"
            result.metadata.update(target_id=int(self.ID), engine="optimized_folded_real",
                                   input="centred even/odd/secondary windows, per-panel median error")
            self.probs = result.output.copy(deep=True)
            self.FPP, self.NFPP = float(result.output.attrs["FPP"]), float(result.output.attrs["NFPP"])
            self.last_run = result
            if output_path is not None:
                result.save(output_path)
            return result

        def _calc_probs_compatibility(self, args, kwargs, output_path, seed):
            from .evidence import real, eclipses
            warnings.warn(
                "Compatibility engine: benchmark-specific frame/null corrections and "
                "FGP covariance orchestration are not automatically applied. "
                "Supply even and odd windows to use the optimized engine. "
                "See docs/architecture.md before interpreting FPP.",
                UserWarning, stacklevel=3,
            )
            counts = (real.POSTERIOR_NSAMPLES, eclipses.POSTERIOR_NSAMPLES)

            def calculate():
                try:
                    super(Target, self).calc_probs(*args, **kwargs)
                    table = self.probs.copy(deep=True)
                    table.attrs.update(FPP=float(self.FPP), NFPP=float(self.NFPP),
                                       engine="research_compatibility")
                    return table
                finally:
                    real.POSTERIOR_NSAMPLES, eclipses.POSTERIOR_NSAMPLES = counts

            self.last_run = run_evidence(
                calculate, seed=seed,
                metadata={"target_id": int(self.ID), "likelihood": "real_compatibility"},
            )
            # Named best-fit columns not present in the historical scenario table.
            self.last_run.metadata["best_fit_extras"] = {
                name: np.array(getattr(self, name), copy=True)
                for name in ("star_num", "u1", "u2", "fluxratio_EB", "fluxratio_comp")
            }
            if output_path is not None:
                self.last_run.save(output_path)
            return self.last_run

        calc_probs.__doc__ = (target.calc_probs.__doc__ or "") + """
        Engine selection (keyword only):
            engine (str): "auto" runs the optimized folded engine when the even and
                odd windows are supplied and no option below excludes it, otherwise
                the compatibility dispatcher; "optimized" raises instead of falling
                back; "compatibility" always runs the original dispatcher.
                The optimized engine fits the even, odd and secondary windows
                (the combined primary window ``time``/``flux_0`` is not used again),
                takes each window's median error, compares every scenario in the
                aperture frame against the same flat null, and needs one fixed
                ``P_orb``, no contrast curve, no ``flatpriors`` or ``drop_scenario``.
                ``filt`` describes the contrast curve and is not used by it.
            eb_eta (float): demographic weight of eclipsing-binary scenarios
                (optimized engine only).
            seed, output_path: reproducible seed and optional .npz destination.
        """

    Target.__module__ = __name__
    Target.__qualname__ = "Target"
    return Target


def __getattr__(name):
    if name == "Target":
        cls = _target_class()
        globals()[name] = cls
        return cls
    raise AttributeError(name)
