# Checking the libraries before building on them

The science in this server is computed by published libraries. Flare detection is done by
[AltaiPony](https://github.com/ekaterinailin/AltaiPony) (Ilin 2021; Ilin et al. 2021) and
the QPP analysis by [AFINO](https://github.com/aringlis/afino_release_version) (Inglis et
al. 2015, 2016). Light curves are read with lightkurve (Lightkurve Collaboration 2018). The
few numbers the server derives from their output are declared as its own in every result,
with the formula for each. Before writing the server I wanted to know how both libraries
behave on real TESS (Ricker et al. 2015) data, and whether the job handling I had in mind
works with the MCP Python SDK. These are my notes on what was run and what came out. The
scripts are in `spikes/`.

Two rules applied throughout. The pass mark for a test was written down before the test was
run. Whenever settings had to be chosen, they were chosen on one set of stars or flares and
then scored a single time on a different set.

## Setup

AltaiPony is pinned to commit `7acd5af` of its master branch (2026-10-15) and AFINO to tag
`v1.0`. The AltaiPony release on PyPI (2.1.2, from 2023) installs but no longer imports with
a current numpy, because its `k2sc` dependency (Aigrain et al. 2016) uses a numpy module that
has been removed. The master branch has dropped that dependency, but it still calls itself
2.1.2, so the commit hash is the only thing that identifies it.

```bash
uv venv --python 3.12 spikes/.envs/master312
uv pip install --python spikes/.envs/master312/bin/python \
  "altaipony @ git+https://github.com/ekaterinailin/AltaiPony@7acd5af1210425cb935b359873f29d9303f65e4f" \
  "afino @ git+https://github.com/aringlis/afino_release_version@6aceac9518fc8056052807e666da9d0c8bebb010" \
  seaborn lightkurve mcp pytest
```

This resolved to lightkurve 2.6.0, numpy 2.5.5 (Harris et al. 2020), scipy 1.18.1 (Virtanen
et al. 2020), astropy 8.0.3 (Astropy Collaboration 2022) and version 2.3.0 of the
[MCP Python SDK](https://github.com/modelcontextprotocol/python-sdk).
Everything imports on Python 3.12 and 3.13 and AFINO's own tests pass. `seaborn` is in the
list because AFINO imports it without declaring it.

The reference tables go in `spikes/.data/reference/` and are not in the repository. The
Günther et al. (2020) flares come from VizieR (Ochsenbein et al. 2000) table
`J/AJ/159/60/table1`, filtered to one star. The Joshi et al. (2025) tables are
`Flare_detections.csv` and `QPP_detections.csv` from
`github.com/aadishj19/QPPs-in-TESS-flares`. Light curves are downloaded by the scripts from
the Mikulski Archive for Space Telescopes (MAST). They are the 2-minute and 20-second light
curves of the SPOC pipeline (Jenkins et al. 2016), and stars are identified by their number
in the TESS Input Catalog (TIC; Stassun et al. 2019).

## Flare detection at 2-minute cadence

The question here was simply whether AltaiPony recovers flares that someone else has already
cataloged. Günther et al. (2020) list individual flares for stars in sectors 1
and 2 and did not use AltaiPony, so their table is an independent reference.

To tune the settings, `v2_tune.py` tried 36 combinations of the detrending and detection
parameters on TIC 140045538 in sector 1, which has 92 flares in the catalog. The chosen
combination was then run once on AU Mic in sector 1, which has 46 catalog flares
(`v2_score.py`). A catalog flare counts as recovered if its peak time falls inside a
detected flare, with two minutes of slack on either side. The pass mark was 80% recovery and
no more than two detections per day that are absent from the catalog.

| | TIC 140045538 (tuning) | AU Mic (scored once) |
|---|---|---|
| Catalog flares recovered | 86 of 92 | 45 of 46 |
| Detections not in the catalog | 0.71 per day | 0.94 per day |

The settings are `detrend(gp_bin_factor=10)` followed by
`find_flares(N1=3, N2=2, N3=2, max_window=None)` on PDCSAP flux. `N1`, `N2` and `N3` are
the thresholds of the detection criteria of Chang et al. (2015), which AltaiPony implements.

Some caution is needed with these numbers. About half of the AU Mic detections are not in the
catalog. On the tuning star, six of the eighteen such detections were inspected. Two were
clear flares that the catalog lacks, some were two-point bumps barely above the noise, and
one was a three-hour event that had merged two small spikes. So a detection that is missing
from the catalog is not necessarily false, but some of them are doubtful. The chosen
settings are also looser than AltaiPony's defaults, which recovered 90% on the tuning star
with far fewer of these extra detections.

Two other things came up. AltaiPony merges the peaks of a complex flare into one event, so
the 46 catalog flares on AU Mic correspond to 27 detections. One large flare on the tuning
star was missed because it sits in a stretch of fewer than ten points between data
gaps, where AltaiPony does not estimate the noise and therefore cannot detect anything.

At this commit AltaiPony has one detrending mode. `mode="savgol"` and `mode="k2sc"` raise an
error.

## Flare detection at 20-second cadence

The 2-minute settings cannot simply be reused at 20 seconds. Several of AltaiPony's
parameters are counted in data points and not in minutes (`N3`, `minsep`, `max_window`,
`gp_bin_factor`), and a 20-second light curve has six times as many points per minute. Run
unchanged on AU Mic in sector 27, the 2-minute settings found only 32 of the 45 flares that
the same settings find in the 2-minute data of that sector.

The test follows the same plan as before. Tuning used AU Mic in sector 27, which was
observed at both cadences, and the three stars with the most flares in the Joshi et al.
(2025) list (TIC 141807839, 364588501 and 220473309). `v3_tune.py` tried 36 combinations on
those 57 light curves. Scoring was done once, with `v3_score.py`, on AU Mic in sector 95 and
on the next five stars in the list (TIC 167551757, 47579336, 150359500, 358176584 and
25118964), 55 light curves in all. The pass marks were that 80% of the 2-minute detections
on AU Mic are also found at 20 seconds, and that 80% of the catalog flares on the five
stars are recovered.

Counting extra detections is harder at 20 seconds, because the faster cadence really does
show more flares. Instead, the detector was run on the detrended light curve flipped about
its median. Flares only go upward, so whatever is detected in the flipped curve is a false
alarm. The pass mark was two per day on every light curve.

Two sets of settings were scored. The first is the one the selection rule picked, which was
the highest recovery among the combinations under the false-alarm limit. It uses
`find_flares(N1=3, N3=2, max_window=60, minsep=18)` and keeps cadences flagged as impulsive
outliers. The second is a stricter combination from the same grid, with `N3=3`, `minsep=3`
and lightkurve's default quality mask.

| | Rule's choice | Stricter |
|---|---|---|
| AU Mic sector 95, 2-minute detections found at 20 s | 45 of 47 | 43 of 47 |
| Catalog flares recovered on the five stars | 134 of 134 | 134 of 134 |
| False alarms in the flipped curves, all 55 light curves | 189 | 34 |
| Worst single light curve | 0.67 per day | 0.49 per day |
| Flares reported on AU Mic sector 95 | 91 | 65 |

Both pass, and the server uses the stricter one, which loses two of the 47 flares on AU Mic
and has between five and six times fewer false alarms. On the tuning data the difference was
larger, 149 against 9.

The catalog comparison did not help to choose between settings. All 119 catalog flares
on the tuning stars were recovered by nearly every combination in the grid, and all 134 on
the test stars by both sets above. The Joshi et al. (2025) list only keeps large and clear
flares, and these eight are the most active stars in it, so this is an easy test. The
comparison with the 2-minute data is the one that discriminates.

The flipped-curve test also has a blind spot. A cosmic ray is an upward spike of one or two
cadences, so it never shows up in the flipped curve. Keeping the impulsive-outlier cadences
lets such spikes through, and on AU Mic in sector 27 six of the 88 detections with the rule's
choice span three cadences or fewer. This is the main reason for preferring the default
mask here, even though the same flag removes real flare cadences in the QPP analysis below.

For comparison, Gilbert et al. (2022) count 125 flares on AU Mic in sector 27 at 20 seconds
and 50 at 2 minutes. In that sector the stricter settings find 65 and the 2-minute settings
45. That the stricter settings also find 65 in sector 95 is a coincidence.

## How complete is the detection?

A flare rate means little without knowing which flares the detector can find.
`v8_completeness.py` adds 480 synthetic flares to the raw light curve of TIC 140045538,
before detrending, and runs the same settings as above. The flares have the shape of the
Mendoza et al. (2022) template, which is AltaiPony's default. AltaiPony has its own
injection and recovery routine (Ilin et al. 2021), but I did not use it. It replaces the error
bars with a single constant, and its recovery function re-runs the detection with default
thresholds instead of the ones in use.

The table gives the fraction of injected flares that were found. Amplitude is in units of
the point-to-point scatter of the light curve and duration is the full width at half
maximum, split into three groups of equal size.

| Amplitude / scatter | 2 to 6.8 min | 6.8 to 19.9 min | 19.9 to 60 min |
|---|---|---|---|
| 1 to 2.3 | 3% | 6% | 2% |
| 2.3 to 5 | 11% | 22% | 41% |
| 5 to 10 | 62% | 95% | 98% |
| 10 to 30 | 88% | 100% | 94% |

Each cell has between 21 and 66 flares, so these are rough. The few recoveries in the top
row are most likely chance overlaps with unrelated detections.

Recovery depends a lot on duration. A short flare has to be about six times the scatter to
be found half the time, while a long one needs about 3.5 times. A single detection limit per
star would therefore be misleading, and the server reports recovery against both amplitude
and duration.

The detrending also removes part of the flare. About 94% of the injected flux of a short
flare survives it, but only about 57% for the longest ones. Those flares are still detected,
but their equivalent durations come out too low.

This was done on one star at 2-minute cadence. The flare model was sampled at the time
stamps and not integrated over the exposure, which slightly favors the shortest flares.

## Calling AFINO

AFINO fits three models to the Fourier power spectrum of a time series, a power law, a
power law with a Gaussian bump and a broken power law, and compares them with the Bayesian
information criterion (Inglis et al. 2015, 2016). A bump model that is preferred by more
than 10 in BIC is taken as a QPP candidate.

AFINO's `analyse_series` returns nothing, prints its results, and always writes to
`~/afino_repository/`, none of which is usable inside a server. However, `v4a_afino_driver.py`
shows that the lower-level `main_analysis` can be called directly for each of the three
models and returns the fit as a dictionary without printing or writing anything. With a fixed
numpy seed, the output is identical between runs.

A few details matter when doing this. AFINO expects times in seconds, while TESS light
curves are in days. Its `prep_series` already normalizes the flux and applies a Hanning
window. The `low_frequency_cutoff` argument keeps the frequencies below the cutoff, which is
the opposite of what its comment says, so I leave it unset. Importing AFINO also pulls in
matplotlib, which writes a font cache to the home directory unless `MPLCONFIGDIR` is set.

## Reproducing the QPP periods of Joshi et al. (2025)

Joshi et al. (2025) report QPPs in 61 flares observed at 20-second cadence. If the server
calls AFINO correctly, it should return the same periods for the same flares.

The procedure of that analysis is as follows. The windows are described in the paper, and
the remaining details come from its code and its first author. For each flare, four windows
are analyzed, namely the flare itself and the same window with its end extended by one, two
and three tau, where tau is half the flare duration. The start is never moved. The PDCSAP
flux in each window goes to AFINO with its three standard models and default limits, without
detrending. The reported result is the shortest window that gives a detection.

I split the 61 flares into 21 for working out the details and 40 for testing, before running
anything. `v4b_tune.py` used the 21 to settle what the paper leaves open, and `v4b_score.py`
then ran the fixed procedure once on the 40. The pass mark was that 70% of them come back as
a detection with a period inside the tabulated width of the spectral peak.

All 21 of the first group reproduce, with the same window as in the published table. Of the
40 test flares, 39 reproduce. The median period difference is zero and the largest is 7.3 s.

The one flare that does not reproduce, TIC 125421413, has a published BIC difference of
10.57 against a threshold of 10, and it came out just below 10 here. Two others (TIC
141807839 and TIC 395130640) are detected one window earlier than in the table, again with
BIC differences close to 10.5. This sensitivity near the threshold showed up elsewhere too.
Changing the random seed moved the BIC difference by up to 7 for some windows, and including
or dropping a single point at the edge of a window moved it by up to 3. The server therefore
fits each window with several seeds and marks a result as marginal when the seeds disagree.

The reproduction above counted a detection when the bump model was preferred over the power
law by more than 10 in BIC and over the broken power law by any margin. The server uses the
BIC threshold of Inglis et al. (2016) against both other models, so the bump model must be
preferred over each by more than 10.

Getting the numbers to match needed one thing I had not expected. lightkurve 2.6.0 changed
what `quality_bitmask="default"` means for TESS and now also removes cadences flagged as
impulsive outliers. The published values only reproduce with the default of versions 2.0 to
2.5, which is bitmask 175. Some of the cadences that the new default removes lie within the
first minute of a flare. The server sets the bitmask explicitly for this reason.

The original analysis standardized the flux in each window before passing it to AFINO. This
turns out to be unnecessary, since the power spectrum is identical with the raw flux. It can
also fail, as in one window where the mean of the standardized flux was exactly zero and
AFINO divided by it.

In most of the fits at least one parameter ended on a limit, and in 33 of the 84 windows of
the first group it was the width of the Gaussian. Seven of those flares are listed with a
width of 0.05, which is AFINO's lower limit. Two entries in the published table (0.02 for
TIC 273416539 and 0.368 for TIC 425933644) lie outside AFINO's limits of 0.05 to 0.25. Both
flares reproduce in period and BIC with fitted widths of 0.05 and 0.19, so these two widths
look like typos in the table.

The column `Error_P` in the published table is the width of the peak in the spectrum
expressed in seconds. It is not a statistical uncertainty on the period, and the server
labels it accordingly.

One fit of the three models takes about 45 s per window on a real flare.

## The server design

Some of these analyses take minutes, and both libraries print to standard output, which is
also the channel an MCP server uses to talk to its client. `spikes/v5_mcp/` is a small test
server that starts each job as a separate process, sends that process's output to a log
file, and gives the job an id derived from the request so that a repeated call finds the
same job.

This works with the SDK's own client. A long job returns an id instead of blocking, a second
identical call does not start a second worker, and the worker keeps running after the client
has gone. It also works in Claude Code 2.1.332 and in Codex CLI 0.170.0. In both, the plot
is returned inline and the model can see it, and a long job comes back as an id that
`get_job` then reports as still running. Codex asks the user to approve each tool call, and
a non-interactive run refuses calls that have not been approved. Claude Desktop has not been
tried.

A few things changed the design. In version 2.3.0 of the SDK the server class is
`mcp.server.mcpserver.MCPServer`, and the `mcp.server.fastmcp` import used in most examples
online no longer exists. A `print` inside the server process that has not been flushed can
still reach the client when the server shuts down, so the server redirects its own standard
output at startup. When the client closes, the SDK kills the whole process group of the
server after two seconds, and the worker only survives because it runs in its own session.
Errors need to be raised as `ToolError`, otherwise the client only sees a generic message.

There was also an accident worth recording, when one scoring run crashed because it opened a
light curve that another run was still downloading into the same directory. Downloads
therefore need a lock, and a file should only appear under its final name once it is
complete.

## Timings

These were measured on a 16-core desktop.

| | |
|---|---|
| Archive search for one star | 11 to 12 s |
| One sector at 2-minute cadence | 2 MB |
| One sector at 20-second cadence | 11.5 MB |
| Detrending and detection, 2-minute | 4 to 8 s |
| Detrending and detection, 20-second | 6 to 9 s |
| AFINO, three models on one window | about 45 s |
| Completeness run on one sector, 2-minute | about 10 min |
| Survey, per star-sector not stored yet, 2-minute (product search, download, detection and plots) | about 25 s |

The survey row was measured later with `survey_flares` on two stars in sector 1, on a laptop
with an AMD Ryzen 7 PRO 7840U (8 cores, 16 threads).

The AFINO time was measured with the linear-algebra library using all cores. However, the
server limits each fit to one thread, and the three models on one window then take less than
a second. A QPP test with five seeds on four windows took about 5 seconds on 8 worker
processes.

## What has not been tested

The false-alarm rate of the QPP procedure was not measured. The server makes a published
method available and does not try to validate it. In particular, I did not run the procedure
on the flares of Joshi et al. (2025) that have no QPP, so the reproduction above only shows
that the published detections come back as detections.

That reproduction takes the start time and duration of each flare from the published table.
The 20-second test shows that AltaiPony finds the catalog flares on eight of the most
active stars, 253 flares out of 3878. Fainter and quieter stars were not tried, and the
flare properties (amplitude, duration, equivalent duration) were not compared.

A comparison between two flare detectors was planned and has been postponed. stella
(Feinstein et al. 2020a,b) needs TensorFlow and its models were trained on 2-minute
data only, and the ARIMA detector of Joshi et al. (2025) is not included here.

Only TESS data has been used.

## References

Aigrain, S., Parviainen, H., & Pope, B. J. S. 2016, MNRAS, 459, 2408,
[ADS](https://ui.adsabs.harvard.edu/abs/2016MNRAS.459.2408A)

Astropy Collaboration, Price-Whelan, A. M., Lim, P. L., et al. 2022, ApJ, 935, 167,
[ADS](https://ui.adsabs.harvard.edu/abs/2022ApJ...935..167A)

Chang, S.-W., Byun, Y.-I., & Hartman, J. D. 2015, ApJ, 814, 35,
[ADS](https://ui.adsabs.harvard.edu/abs/2015ApJ...814...35C)

Feinstein, A. D., Montet, B. T., Ansdell, M., et al. 2020a, AJ, 160, 219,
[ADS](https://ui.adsabs.harvard.edu/abs/2020AJ....160..219F)

Feinstein, A. D., Montet, B. T., & Ansdell, M. 2020b, JOSS, 5, 2347,
[ADS](https://ui.adsabs.harvard.edu/abs/2020JOSS....5.2347F)

Gilbert, E. A., Barclay, T., Quintana, E. V., et al. 2022, AJ, 163, 147,
[ADS](https://ui.adsabs.harvard.edu/abs/2022AJ....163..147G)

Ginsburg, A., Sipőcz, B. M., Brasseur, C. E., et al. 2019, AJ, 157, 98,
[ADS](https://ui.adsabs.harvard.edu/abs/2019AJ....157...98G)

Günther, M. N., Zhan, Z., Seager, S., et al. 2020, AJ, 159, 60,
[ADS](https://ui.adsabs.harvard.edu/abs/2020AJ....159...60G)

Harris, C. R., Millman, K. J., van der Walt, S. J., et al. 2020, Nature, 585, 357,
[ADS](https://ui.adsabs.harvard.edu/abs/2020Natur.585..357H)

Ilin, E. 2021, JOSS, 6, 2845,
[ADS](https://ui.adsabs.harvard.edu/abs/2021JOSS....6.2845I)

Ilin, E., Schmidt, S. J., Poppenhäger, K., et al. 2021, A&A, 645, A42,
[ADS](https://ui.adsabs.harvard.edu/abs/2021A%26A...645A..42I)

Inglis, A. R., Ireland, J., & Dominique, M. 2015, ApJ, 798, 108,
[ADS](https://ui.adsabs.harvard.edu/abs/2015ApJ...798..108I)

Inglis, A. R., Ireland, J., Dennis, B. R., Hayes, L., & Gallagher, P. 2016, ApJ, 833, 284,
[ADS](https://ui.adsabs.harvard.edu/abs/2016ApJ...833..284I)

Jenkins, J. M., Twicken, J. D., McCauliff, S., et al. 2016, Proc. SPIE, 9913, 99133E,
[ADS](https://ui.adsabs.harvard.edu/abs/2016SPIE.9913E..3EJ)

Joshi, A., Van Doorsselaere, T., Lim, D., & Fritzewski, D. J. 2025, A&A, 700, A178,
[ADS](https://ui.adsabs.harvard.edu/abs/2025A%26A...700A.178J)

Lightkurve Collaboration, Cardoso, J. V. d. M., Hedges, C., et al. 2018, Lightkurve: Kepler
and TESS time series analysis in Python, Astrophysics Source Code Library, ascl:1812.013,
[ADS](https://ui.adsabs.harvard.edu/abs/2018ascl.soft12013L)

Mendoza, G. T., Davenport, J. R. A., Agol, E., Jackman, J. A. G., & Hawley, S. L. 2022, AJ,
164, 17, [ADS](https://ui.adsabs.harvard.edu/abs/2022AJ....164...17M)

Ochsenbein, F., Bauer, P., & Marcout, J. 2000, A&AS, 143, 23,
[ADS](https://ui.adsabs.harvard.edu/abs/2000A%26AS..143...23O)

Ricker, G. R., Winn, J. N., Vanderspek, R., et al. 2015, JATIS, 1, 014003,
[ADS](https://ui.adsabs.harvard.edu/abs/2015JATIS...1a4003R)

Stassun, K. G., Oelkers, R. J., Paegert, M., et al. 2019, AJ, 158, 138,
[ADS](https://ui.adsabs.harvard.edu/abs/2019AJ....158..138S)

Virtanen, P., Gommers, R., Oliphant, T. E., et al. 2020, Nature Methods, 17, 261,
[ADS](https://ui.adsabs.harvard.edu/abs/2020NatMe..17..261V)
