# FAQ

## Can I use flare-mcp on the claude.ai website?

No. The server talks over stdio, so the client has to start it as a program on your own
computer, which the website does not do. Clients that start local servers can use it, and
[Installing and connecting](install.md) shows how.

## Why is there no `pip install flare-mcp`?

AltaiPony and AFINO are installed from GitHub at fixed commits, and PyPI does not accept a
package that depends on git URLs. flare-mcp is therefore installed from a clone of the
repository with uv.

## What do I do when a tool answers with a job id?

The analysis is running on your own computer and keeps going if the assistant is closed. Ask
the assistant for the result once, after the time the reply names, and it calls `get_job`. A
running job uses none of your AI usage, but each check by the assistant does, so one check
later is cheaper than many.

## Is a job that has been downloading for a long time stuck?

It may only be slow. The light curves come from MAST, and the archive can be very slow. On one
day in December 2026, the download speed stayed between 0.5 and 12 kB per second for about
three hours and then recovered by itself. A job that reaches the job time limit, 60 minutes by
default, ends as `timed_out`, and the same call made again starts it again. While the archive
is this slow, the choices are to wait until it recovers or to raise
`FLARE_MCP_JOB_TIME_LIMIT_S` for the next attempt, as described under [Settings](settings.md).

## Where are my results, and how do I free disk space?

Results and downloads are in the data folder, which is `~/.flare-mcp` unless `FLARE_MCP_HOME`
names another one. Each run has a folder under `runs/` named by its run id, and the downloaded
light curves are under `mast/`. The folder has a limit of 5 GB by default, and new analysis
jobs are refused while it holds the limit or more. Removing run folders or downloads that are
no longer needed frees space. A detection run is tied to its download. After either one is
removed, `detect_flares` has to be called again before `test_qpp` or `estimate_completeness`
can use that run, and the call downloads the file again if it is gone. The limit is raised
with `FLARE_MCP_MAX_DISK_GB`.

## Why does `test_qpp` refuse a 2-minute run?

At 2-minute cadence the shortest period that can be resolved is 240 seconds, while the bump
model of AFINO stops near 300 seconds. That leaves almost no range of periods to search, so
the test needs a `detect_flares` run at 20-second cadence.

## Is a stationary QPP candidate from `test_qpp` a detection?

Not by itself. The false-alarm rate of the procedure was not measured, so a candidate may be
noise. The oscillation may also come from a neighboring star in the same aperture. A candidate
is a flare to look at more closely, starting with the spectra and the table of fits in the run
folder.

## Can I compare the flare counts of a survey between stars?

The counts of `survey_flares` are raw and should not be compared. They are not corrected for
missed flares, and the share of flares the search finds differs from star to star.
`rank_flare_rates` is the tool for that comparison, because it counts only the sectors that
pass an injection test at the floor you choose.

## What can I do when a star name is not accepted?

Give the TIC id instead, such as `TIC 441420236`. A name is accepted only if exactly one star
of the TESS Input Catalog lies within one arcsecond of the position MAST gives for it.

## Does it run on macOS or Windows?

flare-mcp was developed on Linux. The offline tests also run on macOS in CI.
Windows has not been tried.

## How do I cite flare-mcp?

The detections and the QPP tests are made by the libraries, so the libraries should be cited
first. For flare detection, cite AltaiPony (Ilin 2021; Ilin et al. 2021). For a QPP test,
cite AFINO (Inglis et al. 2015, 2016) and Joshi et al. (2025) for the QPP detection windows.
The light curves are read with lightkurve (Lightkurve Collaboration 2018). The full references
are in the [verification notes](verification.md).

flare-mcp itself is cited with its version and the DOI
[10.5281/zenodo.25305027](https://doi.org/10.5281/zenodo.25305027), which covers all versions
and leads to the newest one. Each version also has its own DOI, listed on that page.
