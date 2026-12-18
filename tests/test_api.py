import importlib
import inspect
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest


def test_import_does_not_load_catalog_clients():
    code = """
import sys
import pentaceratops
from pentaceratops import Target, RunResult, run_evidence
import pentaceratops.companions
assert 'lightkurve' not in sys.modules
assert not any(name.startswith('astroquery') for name in sys.modules)
"""
    subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True)


def test_all_evidence_functions_instrumented_once():
    for name in ("real", "eclipses", "fourier", "fourier_eclipses"):
        module = importlib.import_module("pentaceratops.evidence."+name)
        functions = [func for key, func in vars(module).items()
                     if key.startswith("lnZ_") and inspect.isfunction(func)
                     and func.__module__ == module.__name__]
        assert functions
        for function in functions:
            assert hasattr(function, "__wrapped__")
            assert not hasattr(function.__wrapped__, "__wrapped__")


def test_target_returns_record_without_changing_legacy_sampling_options(monkeypatch):
    from pentaceratops import Target
    from pentaceratops._target import target
    from pentaceratops.evidence import real, eclipses
    counts = real.POSTERIOR_NSAMPLES, eclipses.POSTERIOR_NSAMPLES

    def fake(self, *args, **kwargs):
        assert "output_posteriors" not in kwargs  # No additional random draws.
        real.POSTERIOR_NSAMPLES = 55
        eclipses.POSTERIOR_NSAMPLES = 55
        self.probs = pd.DataFrame({"scenario": ["TP"], "prob": [1.]})
        self.FPP = self.NFPP = 0.
        for name in ("star_num", "u1", "u2", "fluxratio_EB", "fluxratio_comp"):
            setattr(self, name, np.array([1.]))

    monkeypatch.setattr(target, "calc_probs", fake)
    instance = Target.__new__(Target)  # Deliberately bypass network constructor.
    instance.ID = 1
    with pytest.warns(UserWarning, match="Compatibility"):
        result = instance.calc_probs(seed=4)
    assert result is instance.last_run
    assert result.output.attrs["FPP"] == 0.
    assert (real.POSTERIOR_NSAMPLES, eclipses.POSTERIOR_NSAMPLES) == counts


def window_target():
    from pentaceratops import Target
    star = dict(ID=123, mass=1., rad=1., Teff=5700., plx=10., Tmag=10.,
                Jmag=9., Hmag=9., Kmag=9., tdepth=.002, fluxratio=.8)
    instance = Target.__new__(Target)  # Deliberately bypass network constructor.
    instance.ID, instance.mission, instance.trilegal_fname = 123, "TESS", "unused.csv"
    instance.stars = pd.DataFrame([star, dict(star, ID=456, fluxratio=.2)])
    return instance


def windows():
    from test_exposure import synthetic_data
    data = synthetic_data()
    values = {}
    for panel in ("even", "odd", "secondary"):
        values["time_"+panel], values["flux_"+panel] = data[panel+"_time"], data[panel+"_mean_flux"]
        values["err_"+panel] = .1
    order = np.argsort(np.concatenate([values["time_even"], values["time_odd"]]))
    primary = tuple(np.concatenate([values[k+"_even"], values[k+"_odd"]])[order] for k in ("time", "flux"))
    return primary, values


def test_target_windows_run_the_optimized_engine(monkeypatch, tmp_path):
    from pentaceratops import RunResult, hz
    (time, flux), values = windows()
    original, seen = hz.calc_probs_folded_real, {}

    def subset(target, data, **options):  # Three scenarios keep the sampler test short.
        seen.update(data=data, options=options)
        return original(target, data, scenarios=("TP", "EB", "NTP"), **options)

    monkeypatch.setattr(hz, "calc_probs_folded_real", subset)
    instance = window_target()
    destination = tmp_path/"windows.npz"
    result = instance.calc_probs(time, flux, .1, 2., N=8, steps=2, nsamples=3, exptime=10/1440,
                                 posterior_nsamples=11, seed=307, eb_eta=.1,
                                 output_path=destination, **values)
    assert result is instance.last_run
    assert seen["options"]["include_gp"] is False and seen["options"]["primary_only"] is False
    assert seen["options"]["N"] == 8 and seen["options"]["posterior_samples"] == 11
    np.testing.assert_array_equal(seen["data"]["even_sigma"], np.full(len(values["time_even"]), .1))
    assert result.output.attrs["engine"] == "optimized_folded_real"
    assert result.output.attrs["flux_frame"] == "aperture" and result.output.attrs["eb_eta"] == .1
    assert instance.FPP == result.output.attrs["FPP"] and instance.NFPP == result.output.attrs["NFPP"]
    assert list(instance.probs.scenario) == ["TP", "EB", "NTP"]
    saved = RunResult.load(destination)
    np.testing.assert_array_equal(saved.output.lnBF, result.output.lnBF)
    assert saved.output.attrs["engine"] == "optimized_folded_real"
    assert saved.metadata["engine"] == "optimized_folded_real"


def test_target_engine_selection_is_explicit(monkeypatch):
    from pentaceratops import hz
    (time, flux), values = windows()
    instance = window_target()
    primary_only = {k: v for k, v in values.items() if not k.endswith("secondary")}
    seen = {}
    monkeypatch.setattr(hz, "calc_probs_folded_real",
                        lambda target, data, **options: seen.update(options) or pytest.fail("stop"))
    with pytest.raises(pytest.fail.Exception):
        instance.calc_probs(time, flux, .1, 2., **primary_only)
    assert seen["primary_only"] is True
    with pytest.raises(ValueError, match="even and odd windows"):
        instance.calc_probs(time, flux, .1, 2., engine="optimized")
    with pytest.raises(ValueError, match="contrast curve"):
        instance.calc_probs(time, flux, .1, 2., engine="optimized", contrast_curve_file="cc.txt", **values)
    with pytest.raises(ValueError, match="one fixed period"):
        instance.calc_probs(time, flux, .1, [1., 3.], engine="optimized", **values)
    with pytest.raises(ValueError, match="eb_eta"):
        instance.calc_probs(time, flux, .1, 2., eb_eta=.1)
    with pytest.raises(ValueError, match="engine must be"):
        instance.calc_probs(time, flux, .1, 2., engine="fast")


def test_cli_policy(capsys):
    from pentaceratops.cli import main
    assert main(["sampling-policy"]) == 0
    assert '"STP"' in capsys.readouterr().out


def test_existing_destination_rejected_before_computation(tmp_path):
    from pentaceratops import RunResult, run_evidence
    path = RunResult(1).save(tmp_path / "existing.npz")
    def must_not_run():
        pytest.fail("An existing output should stop before any sampling")
    with pytest.raises(FileExistsError):
        run_evidence(must_not_run, output_path=path)
    with pytest.raises(ValueError, match=".npz"):
        run_evidence(must_not_run, output_path=tmp_path / "bad.txt")


def test_recorded_dataframe_does_not_alias_callers_data():
    from pentaceratops import run_evidence
    original = pd.DataFrame({"a": [1.]})
    result = run_evidence(lambda: original)
    original.loc[0, "a"] = 2.
    assert result.output.loc[0, "a"] == 1.


def test_callable_instances_and_partials_are_recordable():
    from functools import partial
    from pentaceratops import run_evidence
    class Callable:
        def __call__(self, value):
            return value + 1
    result = run_evidence(partial(Callable(), 3))
    assert result.output == 4
    assert "Callable" in result.metadata["function"]


def test_transit_dependency_versions_are_recorded(tmp_path):
    from importlib.metadata import version
    from pentaceratops import run_evidence, RunResult
    path = tmp_path / "versions.npz"
    run_evidence(lambda: 1., output_path=path)
    result = RunResult.load(path)
    for name in ("pytransit", "meepmeep", "numba"):
        assert result.metadata[name] == version(name)


def test_doctor_does_not_require_runtime_setuptools(monkeypatch, capsys):
    from pentaceratops import cli
    def installed(name):
        if name == "setuptools":
            raise cli.PackageNotFoundError(name)
        return "test-version"
    monkeypatch.setattr(cli, "version", installed)
    assert cli.main(["doctor"]) == 0
    assert '"setuptools": "not installed"' in capsys.readouterr().out
