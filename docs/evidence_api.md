# Evidence from Python

Create the photometry and the TESS stellar field directly from Python. Neither
CSV needs to be created by hand: `prepare_target` queries the catalog, computes
aperture dilution, obtains the background population, and saves the field.
See [target setup](target_setup.md) for options and existing HZ fields.

```python
from pentaceratops import prepare_target
from pentaceratops.preprocessing.candidate import prepare_candidate
from pentaceratops.evidence import evidence

prepared, prepared_path = prepare_candidate("TOI-700.02", cache_dir="/path/to/cache")
target = prepare_target(prepared, output_dir="/path/to/new_field")
results = evidence(prepared, target=target, likelihood="marginalized", eb_eta=0.1)
```

`prepare_candidate` resolves the ephemeris, downloads photometry when needed,
detrends and folds it, and saves a preparation bundle. It returns **two values**:
`prepared` is the in-memory `RunResult`; `prepared_path` is the saved `.npz`
file. Unpack the pair as shown rather than passing the pair to `evidence`.
Use your candidate identifier and cache directory in place of the example.
This preparation step can be expensive; run real targets in a compute allocation.

Use `likelihood="subtracted"` for the subtracted likelihood; it is the default. This is a direct Python
function: it accepts objects, returns a `RunResult`, and needs no JSON file or
CSV export. The explicit import keeps the existing `pentaceratops.evidence`
package and its low-level scenario modules available.

## Inputs

`prepared` can be any of these:

| Input | Python type | Likelihood |
| --- | --- | --- |
| The result returned by `prepare_candidate`, or its saved `.npz` path | `RunResult`, or `str`/`Path` | Subtracted or marginalized |
| The dictionary returned by `load_folded_real`, or by `folded_real_from_windows` with `include_gp=False` | `dict` of arrays | Subtracted |
| A folded full-orbit object, or its saved directory | `FoldedFourierData`, or `str`/`Path` | Marginalized |

`evidence` works out which one it was given; there is no format argument.

## Reuse preprocessing that has already finished

If you used the provided scripts, for example:

```bash
python examples/tess_candidate.py --target TOI-700.02 --cache-dir /path/to/cache
```

copy the exact filename from the script's `Prepared data: ...` output. The
file is under `<cache_dir>/prepared/` and includes a settings hash; do not
substitute the native-download cache or guess the hash. The Kepler example
script prints the same kind of preparation path.

Reload both products without downloading or detrending again:

```python
from pentaceratops import RunResult, load_target
from pentaceratops.evidence import evidence

prepared = RunResult.load("/path/to/cache/prepared/<candidate>_<hash>.npz")
target = load_target("/path/to/new_field")
results = evidence(prepared, target=target, likelihood="marginalized", eb_eta=0.1)
```

`load_target` reads a directory previously written by `prepare_target`. It
checks the file hashes and needs no network connection. If you only ran the
light-curve script, create the field once with
`target = prepare_target(prepared, output_dir="/path/to/new_field")`.

You may also pass the saved NPZ path directly as the first argument to `evidence`.
The same candidate preparation works with `likelihood="subtracted"` or `"marginalized"`;
the evidence function constructs the corresponding covariance from its saved
PSD and fit state. No preprocessing rerun is needed to switch likelihoods.

For existing likelihood-ready HZ files, reuse the matching `target` field
from above and create `prepared` with the matching loader below. These blocks
continue the preceding setup; the folded files do not contain a stellar field.

```python
from pentaceratops import load_folded_real
from pentaceratops.evidence import evidence

prepared = load_folded_real("/path/to/prepared.npz", "/path/to/folded_posterior.npz")
results = evidence(prepared, target=target, likelihood="subtracted", eb_eta=0.1)
```

```python
from pentaceratops import FoldedFourierData
from pentaceratops.evidence import evidence

# Directory previously written by FoldedFourierData.save(...).
prepared = FoldedFourierData.load("/path/to/folded_fourier")
results = evidence(prepared, target=target, likelihood="marginalized", eb_eta=0.1)
```

### A fold with its own covariance

The marginalized likelihood normally builds the noise covariance of the fold
from a power spectrum. If you already have a fold at twice the period and its
noise matrix, pass them directly; no power spectrum is involved:

```python
from pentaceratops import folded_from_covariance
from pentaceratops.evidence import evidence

prepared = folded_from_covariance(
    native_time,            # true time of every observed exposure [days]
    bin_index,              # folded bin of every exposure, 0 .. m-1
    folded_flux,            # relative flux of the m bins, baseline 1
    period=period_days, epoch=epoch_days, exptime=exposure_days,
    precision=inverse_covariance,   # or covariance=...
)
results = evidence(prepared, target=target, likelihood="marginalized", eb_eta=0.1)
```

Give `covariance` (positive definite) or `precision` (the inverse covariance),
not both. The inverse covariance may be singular, for example when the mean
level of each sector has been marginalized; the likelihood then ignores a
constant added to the model. Bayes factors and FPPs are unaffected by this, but
`lnZ` and `null_loglike` are then defined on the informative directions only
and are not comparable with a run that used a full covariance.

Each scenario's light curve is computed at every `native_time` and averaged
into the bins before it is compared with `folded_flux`. The average is an equal
share per exposure unless `weights` is given. This is exact when the fold is
that same average of the exposures. For a fold weighted by the noise covariance
it is an approximation: the model is treated as constant within a bin, so keep
the bins well below the transit duration.

The matrix and the flux must be in relative-flux units, the times in the time
system of the epoch, and the fold at twice the period.

The paired subtracted-likelihood files and the folded full-orbit directory are different formats from
the candidate-script bundle. See [folded HZ preparation](hz_runs.md) for how
those likelihood-ready products are constructed.

## Stellar-field input

The [target setup guide](target_setup.md) shows how to construct a new TESS
field and save it, and how to load the field from an existing HZ run.

`target` supplies `.mission`, `.stars` and `.trilegal_fname`; it can be an existing
prepared `Target` or an object with those attributes. The attributes, their
types and the columns of the stellar table are listed under
[what the target contains](target_setup.md#what-the-target-contains). `.stars` is the in-memory
stellar DataFrame with the target first, then nearby sources. Its required
columns are `ID, mass, rad, Teff, plx, Tmag, Jmag, Hmag, Kmag, tdepth, fluxratio`.
`tdepth > 0` selects eligible hosts, and `fluxratio` is each host's aperture
flux fraction. The call does not construct or download this field.

J/H/K magnitudes and parallax must be finite for the target. They may be
missing (`NaN`) for resolved neighbors: NTP/NEB/NEBx2P do not use them.
Eligible neighbors still require mass, radius, temperature, TESS magnitude
and aperture flux fraction. Missing infrared photometry never excludes a host.

If the population path is not attached to the object, pass
`trilegal_fname="/path/to/trilegal.csv"`. Optional `molusc_file` supplies the
prepared companion population. Candidate bundles must match the target ID
and mission. Supplied objects are not modified.

For candidate bundles, the function constructs the conditional covariance of the subtracted likelihood
or the full-orbit covariance of the marginalized likelihood from the saved PSD and fit state, without
rerunning detrending. Likelihood-ready dictionaries and folded objects bypass
that step. See [covariance handling](evidence_command.md#what-happens-to-the-saved-photometry).

## Results and saving

```python
table = results.output                          # ID, scenario, lnBF, lnZ, prob, ...
fpp = table.attrs["FPP"]
eb_fpp = table.attrs["FPP_EB"]
weighted_pools = results.sampling
fits = results.metadata["scenario_records"]

results.save("/path/to/results.npz")             # Optional later save
```

Or save in the same call with `output_path="/path/to/results.npz"`. If omitted,
the function only returns the result; it creates no result/configuration files.
Existing output files are rejected before covariance building or sampling.
Resolved arguments, preparation metadata, source versions and hashes of the
population and any loaded preparation files are retained in the result.

## Arguments

`likelihood` is `"subtracted"` (the default) or `"marginalized"`; see
[the two likelihoods](concepts/likelihoods.md). The earlier names `"real"` and
`"fourier"` are accepted as aliases, and results record the new name.

The explicit signature accepts `N`, `steps`, `nsamples`, `seed`,
`posterior_samples`, `parity`, `eb_eta`, `scenarios`, `filt`,
`missing_host_policy`, `trilegal_fname`, `molusc_file`, and `output_path`.
Omitted `N` and `steps` (or explicit `None`) use the shared scenario policy:

| Scenarios | `N` | `steps` |
| --- | ---: | ---: |
| TP, PTP, DTP, NTP, SEBx2P | 100 | 20 |
| SEB, BEBx2P | 200 | 50 |
| STP, BEB | 500 | 50 |
| All remaining scenarios | 200 | 30 |

An explicit integer overrides only that field for every scenario. For example,
`N=300` keeps each scenario's default steps, while `N=500, steps=50` reproduces
the previous uniform effort settings. These are provisional computational
choices, not guarantees of evidence precision.

The table records actual settings in `sampling_N` and `sampling_steps` columns.
Its attributes `sampling_config` and `sampling_policy_version` retain the
resolved policy and override flags; attributes `N` and `steps` retain the
requested global overrides (`None` when the policy supplies that field).
These records survive `RunResult.save` / `load`. See the
[TOI-700.02 subtracted-likelihood timing](evidence-defaults-benchmark-20261010.md)
and [full Fourier timing](evidence-fourier-benchmark-20261010.md) for complete
33-scenario benchmarks of these defaults.

Other defaults remain seed 42, 2000 posterior draws, profile parity, and eta=1.
Exposure integration defaults to 20 subsamples for the subtracted likelihood and 7 for the marginalized one. The example explicitly chooses the paper odds, eta=0.1.

`primary_only`, `include_gp` and `timing_policy` apply to the subtracted
likelihood only, defaulting to `False`, `True` and `"observed"`. Explicit false
values are honored; these options are rejected for the marginalized likelihood.
Primary-only mode requires a matching likelihood-ready preparation and cannot
discard a candidate bundle's secondary observations. Use
`timing_policy="legacy"` for the archived timing rule of the subtracted
likelihood. The existing ordinary-EB secondary penalty remains unchanged.

`free_epoch` and `epoch_sigma` apply to both likelihoods. The epoch is fixed by
default. With `free_epoch=True` every scenario samples one extra parameter, the transit time
minus the supplied epoch, with a zero-mean Gaussian prior; all eclipses of a
scenario move together. `epoch_sigma` is the prior width in days and should be
the epoch uncertainty at the observed transits, for example the catalogue epoch
and period errors propagated to the middle of the data. When omitted it is
3 minutes (`pentaceratops.evidence.joint_fourier.DEFAULT_EPOCH_SIGMA`).
With a fixed epoch a timing error of about a minute is absorbed by eccentricity
at high SNR, so consider `free_epoch=True` for high-SNR candidates.
The table gains `epoch_offset` and `epoch_offset_err` columns (posterior mean
and standard deviation in days) and the records keep the offset samples as
`epoch_offset` and `posterior_epoch_offset`. For the subtracted likelihood, the offset moves the
modelled eclipses; the window-support tests and the centred no-secondary
constraint keep their fixed-epoch form.

Omit `scenarios` for all eligible hypotheses. An explicit subset produces a
conditional FPP. The sampler settings are effort controls, not a convergence
guarantee. Inference is sequential within a target; use isolated processes,
not concurrent threads, for multiple targets.
