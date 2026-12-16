# flare-mcp

[![tests](https://github.com/aadishj19/flare-mcp/actions/workflows/tests.yml/badge.svg)](https://github.com/aadishj19/flare-mcp/actions/workflows/tests.yml) ![Python 3.12 | 3.13](https://img.shields.io/badge/python-3.12%20%7C%203.13-blue) [![License: MIT](https://img.shields.io/badge/license-MIT-green)](https://github.com/aadishj19/flare-mcp/blob/main/LICENSE) [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25305027.svg)](https://doi.org/10.5281/zenodo.25305027)

flare-mcp is an MCP server for studying stellar flares and quasi-periodic pulsations (QPPs) in
TESS light curves by asking an AI assistant, without writing the analysis pipeline yourself.
Flares are detected by AltaiPony and QPPs are detected by AFINO. Every number is computed by a
published library, except those that the server works out from a library's output and labels
as its own.

Version `0.1.0` has seven tools and is installed from GitHub. The documentation, with a
tutorial and an FAQ, is at [flare-mcp.readthedocs.io](https://flare-mcp.readthedocs.io/en/latest/).

## An example

The call `detect_flares(target="AU Mic", sector=27, cadence=20)` searches the 20-second light
curve of AU Mic in sector 27 for flares. The first call took longer than the default wait of
20 seconds and answered with a job id, and the result that `get_job` then returned starts like
this.

```text
AltaiPony found 65 flares in TIC 441420236, sector 27, 20 s cadence, in the 100445 cadences left after cleaning. The 10 with the largest equivalent duration are listed. Run id bae921af31415c15.
flare 54: 2056.817381 to 2056.998862 BTJD, 261.3 min, ampl 0.03018, ED 78.7 +- 0.14 s, peak* 2056.917612, S/N* 72.2, cadences* 783
flare 46: 2053.416210 to 2053.487738 BTJD, 103.0 min, ampl 0.04162, ED 46.02 +- 0.066 s, peak* 2053.429404, S/N* 135, cadences* 310
flare 5: 2037.662197 to 2037.741366 BTJD, 114.0 min, ampl 0.04333, ED 34.65 +- 0.1 s, peak* 2037.675392, S/N* 68.5, cadences* 343
flare 16: 2042.473437 to 2042.540569 BTJD, 96.7 min, ampl 0.02567, ED 18.06 +- 0.018 s, peak* 2042.485243, S/N* 459, cadences* 290
flare 56: 2057.786595 to 2057.844234 BTJD, 83.0 min, ampl 0.02929, ED 17.34 +- 0.088 s, peak* 2057.800021, S/N* 46, cadences* 250
flare 49: 2054.265288 to 2054.336816 BTJD, 103.0 min, ampl 0.007986, ED 16.44 +- 0.13 s, peak* 2054.293298, S/N* 19.9, cadences* 309
flare 42: 2051.431010 to 2051.491659 BTJD, 87.3 min, ampl 0.008301, ED 13.97 +- 0.091 s, peak* 2051.444668, S/N* 38.2, cadences* 262
flare 57: 2058.227105 to 2058.293309 BTJD, 95.3 min, ampl 0.008873, ED 12.46 +- 0.028 s, peak* 2058.241688, S/N* 148, cadences* 287
flare 62: 2059.535671 to 2059.580810 BTJD, 65.0 min, ampl 0.01453, ED 9.484 +- 0.12 s, peak* 2059.547708, S/N* 20.9, cadences* 196
flare 59: 2058.824096 to 2058.866689 BTJD, 61.3 min, ampl 0.01409, ED 8.6 +- 0.11 s, peak* 2058.838680, S/N* 23.8, cadences* 182
Start, stop, amplitude (ampl_rec) and equivalent duration (ED, ed_rec) come from AltaiPony's flare table; the duration is AltaiPony's dur converted from days to minutes. * Computed by flare-mcp, not by a library: tpeak = time of the highest detrended flux from istart to istop (BTJD); peak_snr = max of (detrended_flux - it_med) / detrended_flux_err from istart to istop; n_cadences = istop - istart + 1. All rounded here; flares.csv has every value at full precision, dur in days.
Warning: 'AU Mic' was matched by position only. MAST turned the name into sky coordinates, and TIC 441420236 is the only catalog star within 1 arcsec of them. For a cluster or a multiple system this can be one arbitrary member, so give the TIC id directly for those.
Warning: A flare from a neighboring star in the same photometric aperture is not ruled out: flare-mcp does not check which star in the aperture flared.
Warning: Equivalent durations of long flares are underestimated, because the detrending removes part of the flare. In an injection test on one star at 2-minute cadence, about 94% of the injected flux survived for the shortest flares and only about 57% for the longest, which had a full width at half maximum of 20 to 60 minutes. This was not measured at 20-second cadence.
Note: At 20 s cadence max_window is set (60 cadences), and with a maximum window AltaiPony's window detector does not use N2. N2=2 is passed as in the scored settings, but it has no effect.
[...]
```

The reply goes on with the data file, the library calls and versions, and the saved files. One
of those files is the plot below.

![Light curve of AU Mic in TESS sector 27 with the detected flares](docs/img/au-mic-s27-20s-overview.png)

Overview plot of run `bae921af31415c15`. Panel (a) shows the PDCSAP flux with the detrending
model. Panel (b) shows the detrended flux, with the detected flares shaded and their peaks
marked.

The assistant receives this text, with a screen-size copy of the plot when one could be made,
and words its own answer from them.

## Tools

| Tool | What it does | Computed by |
| --- | --- | --- |
| `find_observations` | Lists the TESS light curves that exist for one star and downloads nothing | lightkurve (archive search at MAST) and astroquery (name lookup in the TESS Input Catalog) |
| `detect_flares` | Finds flares in one TESS light curve of one star and returns a flare table | lightkurve and AltaiPony, with three numbers derived by flare-mcp |
| `test_qpp` | Tests one flare of a 20-second `detect_flares` run for a stationary QPP | AFINO, with windows and verdicts by flare-mcp |
| `estimate_completeness` | Adds synthetic flares to the light curve of a `detect_flares` run and reports the fraction recovered against amplitude and duration | AltaiPony (flare shape, detection, matching) and astropy (intervals), with flare-mcp's own injection |
| `rank_flare_rates` | Ranks stars by their rate of flares at or above an equivalent-duration floor that you choose, counting only the sectors that pass an injection test at that floor | lightkurve, AltaiPony and astropy (intervals), with flare-mcp's own counting and pooling |
| `survey_flares` | Detects flares in the SPOC light curves of a list of stars at one cadence and returns tables of raw counts, with an optional QPP test of the largest flares | as `detect_flares`, and as `test_qpp` when QPP tests are asked for at 20-second cadence, with flare-mcp's own counting |
| `get_job` | Reports the state of a job that another tool started, with its result when it is done | nothing computed |

What each tool takes and returns, and which of its steps are flare-mcp's own, is described in
[`docs/tools.md`](docs/tools.md).

<!-- site: install start -->

## Installing

Python 3.12 is the supported version, and the package also installs on 3.13. AltaiPony and
AFINO are installed from GitHub at fixed commits, because the AltaiPony release on PyPI no
longer imports with a current numpy and AFINO is not on PyPI. PyPI does not accept packages
that depend on git URLs, so flare-mcp cannot be published there either and is installed from
GitHub with [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/aadishj19/flare-mcp.git
cd flare-mcp
uv sync
```

## Connecting it to an MCP client

The server talks over stdio, so it works with MCP clients that start local servers
themselves. In Claude Code it is added with

```bash
claude mcp add flare-mcp -- uv run --directory /path/to/flare-mcp flare-mcp
```

Most other clients take the command and its arguments in a JSON configuration, usually of
this form.

```json
{
  "mcpServers": {
    "flare-mcp": {
      "command": "uv",
      "args": ["run", "--directory", "/path/to/flare-mcp", "flare-mcp"]
    }
  }
}
```

The test server described in [`docs/verification.md`](docs/verification.md) worked in Claude Code 2.1.332 and Codex
CLI 0.170.0. Other clients have not been tried.

<!-- site: install end -->

## How the numbers are made

AltaiPony and AFINO are installed at fixed commits. A detection run stores a record of the
library calls that read, clean, detrend and search the light curve, with the arguments passed.
A ranking or a survey stores its detections as ordinary runs with their own run ids. A number
that flare-mcp derives from a library's output is marked as its own and comes with its formula.
The detection settings were scored on light curves not used for tuning. The AFINO calls
and the windows were checked by reproducing the published periods of Joshi et al. (2025) on
flares held back for testing, with the flare boundaries of that paper. Both checks are written
up in
[`docs/verification.md`](docs/verification.md), and the steps of each tool are described in
[`docs/tools.md`](docs/tools.md).

## What it does not do

flare-mcp works only with TESS data, and it analyzes only the SPOC light curves at 20-second
and 2-minute cadence. The false-alarm rate of the QPP procedure was not measured, so a QPP
candidate is not a confirmed QPP. A flare from a neighboring star in the same aperture cannot
be ruled out. The counts of `survey_flares` are raw and are not meant for comparing stars,
which is what `rank_flare_rates` does.

flare-mcp was developed on Linux. The offline tests also run on macOS in CI.
Windows has not been tried.

## Tests

`uv run pytest` runs the tests that need no network. `uv run pytest -m remote` runs the ones
that query MAST.

The test scripts were written with AI assistance and checked by the author.

## Libraries and data

Flare detection uses AltaiPony (Ilin 2021; Ilin et al. 2021) and the QPP test uses AFINO
(Inglis et al. 2015, 2016), with the windows of Joshi et al. (2025). The archive is searched
with lightkurve (Lightkurve Collaboration 2018), and the light curves are also read with it.
Star names are looked up with astroquery (Ginsburg et al. 2019).
The data are TESS (Ricker et al. 2015) light curves from the SPOC pipeline (Jenkins et al.
2016), and stars are identified by their number in the TESS Input Catalog (Stassun et al.
2019). The intervals on recovery fractions and flare rates come from astropy (Astropy
Collaboration 2022), and the synthetic flares follow the flare template of Mendoza et al.
(2022). The full references are in [`docs/verification.md`](docs/verification.md).

## License

MIT, see [LICENSE](https://github.com/aadishj19/flare-mcp/blob/main/LICENSE).
