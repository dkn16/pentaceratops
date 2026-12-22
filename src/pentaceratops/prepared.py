"""Direct Python evidence calls and an optional JSON/file configuration wrapper."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from numbers import Integral

import numpy as np
import pandas as pd

from . import hz
from .preprocessing.folded import FoldedFourierData, load_folded_real
from .results import RunResult
from .sampling.records import snapshot


COMMON_DEFAULTS = dict(N=None, steps=None, seed=42, posterior_samples=2000,
                       parity="profile", eb_eta=1., missing_host_policy="error",
                       free_epoch=False, epoch_sigma=None)
COMMON_OPTIONS = set(COMMON_DEFAULTS) | {"nsamples", "scenarios", "filt"}
REAL_OPTIONS = {"primary_only", "include_gp", "timing_policy"}
FOURIER_OPTIONS = {"fold"}   # how a candidate preparation is folded: "fast" or "accurate"
# Public likelihood names follow the paper. "real" and "fourier" are the earlier names of the same two
# likelihoods; they remain accepted and are the internal labels used below.
LIKELIHOOD_NAMES = {"subtracted": "real", "marginalized": "fourier", "real": "real", "fourier": "fourier"}
PAPER_NAMES = {"real": "subtracted", "fourier": "marginalized"}


def likelihood_domain(name):
    """Return the internal label, "real" or "fourier", of a likelihood name.

    "subtracted" (stellar variability estimated and subtracted) and "marginalized"
    (variability integrated over with its power spectrum) are the public names;
    the earlier names "real" and "fourier" are accepted as aliases.
    """
    if isinstance(name, str) and name in LIKELIHOOD_NAMES:
        return LIKELIHOOD_NAMES[name]
    raise ValueError('likelihood must be "subtracted" or "marginalized"')


def _keys(mapping, allowed, label):
    if not isinstance(mapping, dict):
        raise ValueError(f"{label} must be a JSON object")
    unknown = set(mapping)-set(allowed)
    if unknown:
        raise ValueError(f"Unknown {label} fields: {sorted(unknown)}")


def _path(value, base):
    if not isinstance(value, (str, Path)) or not str(value):
        raise ValueError("File paths must be nonempty strings")
    path = Path(value).expanduser()
    return (path if path.is_absolute() else base/path).resolve()


def _fingerprint(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024**2), b""):
            digest.update(chunk)
    return dict(path=str(path), sha256=digest.hexdigest())


def _field(path, mission, target_id):
    stars = path.copy(deep=True) if isinstance(path, pd.DataFrame) else pd.read_csv(path)
    stars = stars.reset_index(drop=True)
    required = {"ID", "mass", "rad", "Teff", "plx", "Tmag", "Jmag", "Hmag", "Kmag",
                "tdepth", "fluxratio"}
    if not required.issubset(stars):
        raise ValueError(f"Stellar CSV is missing columns: {sorted(required-set(stars))}")
    if stars.empty or stars.ID.duplicated().any():
        raise ValueError("Stellar CSV must contain unique hosts, with the target first")
    if (isinstance(target_id, (bool, np.bool_)) or not isinstance(target_id, Integral) or target_id <= 0
            or not np.all(np.isfinite(stars.ID) & (stars.ID > 0) & (stars.ID == np.floor(stars.ID)))):
        raise ValueError("target_id and stellar IDs must be positive integers")
    if int(stars.iloc[0].ID) != target_id or not stars.iloc[0].tdepth > 0:
        raise ValueError("First stellar row must be the eligible configured target")
    eligible = stars[stars.tdepth > 0]
    for key in ("Tmag", "fluxratio"):
        if not np.isfinite(eligible[key]).all():
            ids = eligible.loc[~np.isfinite(eligible[key]), "ID"].astype(int).tolist()
            raise ValueError(f"Require finite {key} for eligible hosts {ids}")
    # Only the target has companion/background scenarios. Resolved neighbors
    # run NTP/NEB/NEBx2P, whose TP/EB wrappers do not consume J/H/K or parallax.
    # Preserve unavailable catalog values instead of inventing photometry or
    # removing otherwise eligible neighbors from the hypothesis set.
    for key in ("plx", "Jmag", "Hmag", "Kmag"):
        if not np.isfinite(stars.iloc[0][key]):
            raise ValueError(f"Require finite {key} for target {target_id}")
    if not ((eligible.fluxratio > 0) & (eligible.fluxratio <= 1)).all():
        raise ValueError("Eligible host fluxratio must be in (0, 1]")
    return SimpleNamespace(mission=mission, stars=stars, ID=target_id)


def _stellar_parameters(target, missing_host_policy):
    for index, star in target.stars.iterrows():
        if star.tdepth > 0:
            for key in ("mass", "rad", "Teff"):
                if (not np.isfinite(star[key]) or star[key] <= 0) and (
                        index == 0 or missing_host_policy == "error"):
                    raise ValueError(f"Invalid {key} for host {star.ID}; supply stellar inputs")


def _options(domain, settings):
    domain = likelihood_domain(domain)
    allowed = COMMON_OPTIONS | (REAL_OPTIONS if domain == "real" else FOURIER_OPTIONS)
    _keys(settings, allowed, "settings")
    options = dict(COMMON_DEFAULTS, nsamples=20 if domain == "real" else 7)
    if domain == "real":
        options.update(primary_only=False, include_gp=True, timing_policy="observed")
    else:
        options.update(fold="fast")
    options.update(settings)
    for key in ("N", "steps", "nsamples", "posterior_samples"):
        if key in ("N", "steps") and options[key] is None:
            continue
        hz._positive_integer(options[key], key)
    if (isinstance(options["seed"], (bool, np.bool_)) or not isinstance(options["seed"], Integral)
            or not 0 <= options["seed"] < 2**32):
        raise ValueError("seed must be a nonnegative 32-bit integer")
    if not np.isfinite(options["eb_eta"]) or options["eb_eta"] < 0:
        raise ValueError("eb_eta must be finite and nonnegative")
    if options["parity"] not in ("profile", "marginalize"):
        raise ValueError("parity must be profile or marginalize")
    if options["missing_host_policy"] not in ("error", "solar"):
        raise ValueError("missing_host_policy must be error or solar")
    if domain == "real":
        for key in ("primary_only", "include_gp"):
            if not isinstance(options[key], bool):
                raise ValueError(f"{key} must be a boolean")
        if options["timing_policy"] not in ("observed", "legacy"):
            raise ValueError("timing_policy must be observed or legacy")
    else:
        from .preprocessing.folded_covariance import check_fold
        check_fold(options["fold"])
    from .evidence.joint_fourier import resolve_epoch_sigma
    resolve_epoch_sigma(options["free_epoch"], options["epoch_sigma"])
    selected = options.get("scenarios")
    if selected is not None and (not isinstance(selected, (list, tuple)) or not selected
            or any(not isinstance(s, str) for s in selected)
            or len(set(selected)) != len(selected)
            or set(selected)-set((*hz.FAMILIES, "NTP", "NEB", "NEBx2P"))):
        raise ValueError("scenarios must contain unique supported labels")
    return options


def evidence(prepared, *, target, likelihood="subtracted", N=None, steps=None, nsamples=None,
             seed=42, posterior_samples=2000, parity="profile", eb_eta=1.,
             trilegal_fname=None, molusc_file=None, filt=None, scenarios=None,
             missing_host_policy="error", primary_only=None, include_gp=None,
             timing_policy=None, free_epoch=None, epoch_sigma=None, fold=None, output_path=None):
    """Return evidence, FPPs and posterior pools for preprocessed photometry.

    Import with ``from pentaceratops.evidence import evidence``. ``prepared``
    accepts the RunResult returned by prepare_candidate (or its NPZ path), a
    load_folded_real dictionary, or FoldedFourierData (or its saved directory).
    ``target`` supplies .mission, .stars and optionally .trilegal_fname; the
    first stellar row must be the target. No JSON or CSV export is required.

    likelihood is "subtracted" (stellar variability estimated and subtracted; the
    default) or "marginalized" (variability integrated over using its power
    spectrum). The earlier names "real" and "fourier" are accepted as aliases.

    A candidate bundle's fixed saved PSD is propagated without refitting it.
    Existing likelihood-ready objects are used directly. No files are written
    unless output_path is supplied; the returned RunResult can be saved later.
    All target/nearby scenarios run by default. A scenarios subset reports a
    conditional FPP. No catalog lookup or population download is performed.

    N/steps default to the shared per-scenario sampling policy. An explicit
    integer overrides only that field for every scenario; None uses the policy.
    Resolved settings and the policy version are saved in output.attrs.
    Exposure subsamples default to 20 for subtracted or 7 for marginalized.
    primary_only/include_gp/timing_policy apply to the subtracted likelihood only
    and default to False/True/observed; supplying them for the marginalized
    likelihood is an error. Use eb_eta=0.1 for the paper odds.

    free_epoch=True (default False) samples a transit-time offset from the
    supplied epoch in every scenario, with a zero-mean Gaussian prior of width
    epoch_sigma in days (default 3 minutes). It applies to both likelihoods.

    fold applies to the marginalized likelihood when the fold is built here
    from a candidate bundle. "fast" (default) averages the observations of each
    phase bin with equal weights. "accurate" weights them by the inverse noise
    covariance of their sector, which keeps the information of the unfolded
    observations; preparation is slower, sampling costs the same. A ready
    FoldedFourierData already has its fold, so supplying fold with one is an
    error.
    """
    settings = dict(N=N, steps=steps, seed=seed, posterior_samples=posterior_samples,
                    parity=parity, eb_eta=eb_eta, missing_host_policy=missing_host_policy)
    for key, value in (("nsamples", nsamples), ("filt", filt), ("scenarios", scenarios),
                       ("primary_only", primary_only), ("include_gp", include_gp),
                       ("timing_policy", timing_policy), ("free_epoch", free_epoch),
                       ("epoch_sigma", epoch_sigma), ("fold", fold)):
        if value is not None:
            settings[key] = value
    domain = likelihood_domain(likelihood)
    options = _options(domain, settings)
    destination = None if output_path is None else _path(output_path, Path.cwd())
    if destination is not None:
        RunResult.check_destination(destination)
    mission = hz._mission(target)
    stars = getattr(target, "stars", None)
    if not isinstance(stars, pd.DataFrame) or stars.empty or "ID" not in stars:
        raise ValueError("target.stars must be a nonempty prepared stellar table")
    target_id = getattr(target, "ID", None)
    if target_id is None:
        first = stars.iloc[0].ID
        if not np.isfinite(first) or first != int(first):
            raise ValueError("First stellar ID must be an integer")
        target_id = int(first)
    population = trilegal_fname if trilegal_fname is not None else getattr(target, "trilegal_fname", None)
    if population is None:
        raise ValueError("Supply trilegal_fname or target.trilegal_fname")
    population = _path(population, Path.cwd())
    molusc = None if molusc_file is None else _path(molusc_file, Path.cwd())
    host = _field(stars, mission, target_id)
    _stellar_parameters(host, options["missing_host_policy"])
    files = [population] + ([] if molusc is None else [molusc])
    path = _path(prepared, Path.cwd()) if isinstance(prepared, (str, Path)) else None
    if path is not None:
        if path.is_dir():
            if domain != "fourier":
                raise ValueError('A saved FoldedFourierData directory requires likelihood="marginalized"')
            files += [path/"fold.json", path/"fold_map.npz", path/"block/block.json"]
            files += [path/"block"/(key+".npy")
                      for key in ("time", "flux", "precision", "projected_residual", "sigma")]
        else:
            files.append(path)
    for file in files:
        if not file.is_file():
            raise FileNotFoundError(f"Required evidence input missing: {file}")
    provenance = [_fingerprint(file) for file in files]
    if path is not None:
        prepared = FoldedFourierData.load(path) if path.is_dir() else RunResult.load(path)
    preparation_metadata = None
    if isinstance(prepared, RunResult):
        if options.get("primary_only"):
            raise ValueError("Candidate bundles contain secondary data; use explicit primary-only folded Real inputs")
        candidate = prepared.metadata.get("settings", {}).get("candidate", {})
        if candidate.get("mission") != mission or candidate.get("host_id") != target_id:
            raise ValueError("Prepared candidate and target/mission do not match")
        from .preprocessing.evidence_inputs import candidate_folded_real, candidate_folded_fourier
        preparation_metadata = snapshot(prepared.metadata)
        data = (candidate_folded_real(prepared) if domain == "real"
                else candidate_folded_fourier(prepared, fold=options["fold"]))
        kind = "candidate"
    elif isinstance(prepared, FoldedFourierData) and domain == "fourier":
        if "fold" in settings:
            raise ValueError("fold applies to candidate bundles; a FoldedFourierData is already folded")
        data, kind = prepared, "folded_fourier"
    elif isinstance(prepared, dict) and domain == "real":
        data, kind = prepared, "folded_real"
    else:
        raise TypeError("prepared must be a candidate RunResult/NPZ, a folded Real dictionary, "
                        "or FoldedFourierData/directory matching the likelihood")
    calculate = hz.calc_probs_folded_real if domain == "real" else hz.calc_probs_folded_fourier
    result = calculate(host, data, trilegal_fname=str(population),
                       molusc_file=None if molusc is None else str(molusc),
                       **{key: value for key, value in options.items() if key != "fold"})
    result.metadata["evidence_call"] = dict(input_format=kind, likelihood=PAPER_NAMES[domain],
        resolved_settings=options, files=provenance, preparation_metadata=preparation_metadata,
        output_path=None if destination is None else str(destination))
    if destination is not None:
        result.save(destination)
    return result


def run_prepared(config_path, *, likelihood=None, output_path=None, **overrides):
    """Run all eligible evidence scenarios from a local JSON configuration.

    Paths in the config are relative to its directory. An explicit output_path
    override is relative to the caller's working directory. Other overrides
    replace config settings, which replace the recorded HZ API defaults.
    No catalogs, PSD fits, or source-population downloads are performed.
    """
    config_path = Path(config_path).expanduser().resolve()
    config = json.loads(config_path.read_text())
    _keys(config, {"schema_version", "mission", "target_id", "stars", "trilegal",
                   "molusc", "input", "likelihood", "settings", "output"}, "configuration")
    if config.get("schema_version") != 1:
        raise ValueError("Require evidence configuration schema_version=1")
    missing = {"mission", "target_id", "stars", "trilegal", "input"}-set(config)
    if missing:
        raise ValueError(f"Missing configuration fields: {sorted(missing)}")
    mission = config["mission"]
    if mission not in ("TESS", "Kepler", "K2"):
        raise ValueError("mission must be TESS, Kepler, or K2")
    domain = likelihood_domain(config.get("likelihood", "subtracted") if likelihood is None else likelihood)
    allowed = COMMON_OPTIONS | (REAL_OPTIONS if domain == "real" else FOURIER_OPTIONS)
    settings = config.get("settings", {})
    _keys(settings, allowed, "settings")
    _keys(overrides, allowed, "overrides")
    options = _options(domain, dict(settings, **overrides))
    base = config_path.parent
    if output_path is None and "output" not in config:
        raise ValueError("Supply output in the config or --output on the command line")
    destination = _path(config["output"], base) if output_path is None else _path(output_path, Path.cwd())
    RunResult.check_destination(destination)
    inputs = config["input"]
    _keys(inputs, {"format", "path", "prepared", "posterior", "directory"}, "input")
    kind = inputs.get("format")
    required = {"candidate": {"path"}, "folded_real": {"prepared", "posterior"},
                "folded_fourier": {"directory"}}.get(kind)
    if required is None or set(inputs) != {"format"} | required:
        raise ValueError("input requires format=candidate/path, folded_real/prepared/posterior, "
                         "or folded_fourier/directory")
    if kind != "candidate" and kind != "folded_"+domain:
        raise ValueError("Input format does not match the requested likelihood")
    if kind == "candidate" and options.get("primary_only"):
        raise ValueError("Candidate bundles contain secondary data; use explicit primary-only folded_real inputs")
    paths = {name: _path(inputs[name], base) for name in required}
    star_path, population = (_path(config[key], base) for key in ("stars", "trilegal"))
    molusc = None if config.get("molusc") is None else _path(config["molusc"], base)
    files = [config_path, star_path, population] + ([] if molusc is None else [molusc])
    if kind == "folded_fourier":
        directory = paths["directory"]
        files += [directory/"fold.json", directory/"fold_map.npz", directory/"block/block.json"]
        files += [directory/"block"/(key+".npy")
                  for key in ("time", "flux", "precision", "projected_residual", "sigma")]
    else:
        files += list(paths.values())
    for path in files:
        if not path.is_file():
            raise FileNotFoundError(f"Required evidence input missing: {path}")
    target = _field(star_path, mission, config["target_id"])
    _stellar_parameters(target, options["missing_host_policy"])
    provenance = [_fingerprint(path) for path in files]
    if kind == "candidate":
        from .preprocessing.evidence_inputs import candidate_folded_real, candidate_folded_fourier
        saved = RunResult.load(paths["path"])
        candidate = saved.metadata.get("settings", {}).get("candidate", {})
        if candidate.get("mission") != mission or candidate.get("host_id") != config["target_id"]:
            raise ValueError("Prepared candidate and configured target/mission do not match")
        data = (candidate_folded_real(saved) if domain == "real"
                else candidate_folded_fourier(saved, fold=options["fold"]))
    elif kind == "folded_real":
        data = load_folded_real(paths["prepared"], paths["posterior"],
                                primary_only=options["primary_only"])
    else:
        if "fold" in settings or "fold" in overrides:
            raise ValueError("fold applies to candidate bundles; a saved folded directory is already folded")
        data = FoldedFourierData.load(paths["directory"])
    result = evidence(data, target=target, likelihood=domain, trilegal_fname=str(population),
                       molusc_file=None if molusc is None else str(molusc),
                       **{key: value for key, value in options.items() if key != "fold"})
    result.metadata["prepared_run"] = dict(schema_version=1, likelihood=PAPER_NAMES[domain], input_format=kind,
        configuration=config, resolved_settings=options, files=provenance, output_path=str(destination),
        preparation="fixed saved PSD; no detrending refit" if kind == "candidate" else "loaded prepared likelihood inputs")
    result.save(destination)
    return result
