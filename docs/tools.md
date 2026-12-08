# The tools

flare-mcp has seven tools for studying flares and quasi-periodic pulsations (QPPs) in TESS
light curves, and this page describes what each one takes, what it returns and which library
computes its numbers. A number that the server works out from a library's output is labeled as
its own, and the sections below say which steps those are. Every result also carries the full
description of those steps.

## `find_observations`

`find_observations` takes a TIC id such as `TIC 441420236` or a star name such as `AU Mic`,
and lists the TESS light curves of that star with sector, cadence, pipeline, year and file
name. It downloads nothing. To resolve a name, the tool looks it up in the TESS Input Catalog
at MAST and accepts it only if exactly one star lies within one arcsecond of the position
MAST gives for it. Otherwise, the tool asks for the TIC id. Since the match is by position
only, a cluster or a multiple system may come out as one arbitrary member, so for those the
TIC id should be given. Only light curves of that one star are listed, so the light curves of
a neighbor never appear. The server analyzes only the SPOC light curves at 20-second and
2-minute cadence. Full-frame-image products and other pipelines are listed but marked as not
analyzable. An archive search takes 11 to 12 seconds, so a search that found light curves is
kept for seven days in `~/.flare-mcp`. An empty answer is not kept. The `FLARE_MCP_HOME`
environment variable moves that folder.

## `detect_flares`

`detect_flares` takes a star, a sector and a cadence of 20 or 120 seconds and searches that
SPOC light curve for flares. Every step is a call into a published library. lightkurve reads
the file, removes the cadences flagged by quality bitmask 17087 (the default mask of
lightkurve 2.6.0) and drops cadences without flux or flux uncertainty. AltaiPony then
detrends the PDCSAP flux and finds the flares. The start and stop time, duration, amplitude
and equivalent duration with its error come unchanged from the flare table of AltaiPony.
Three numbers are computed by flare-mcp from the AltaiPony output: the peak time, the peak
signal-to-noise and the number of cadences in the flare. The result marks them as such and
gives the formula for each.

The default settings are the ones scored in [`docs/verification.md`](verification.md). At 2-minute cadence, they
recovered 45 of the 46 cataloged flares on AU Mic in sector 1. At 20-second cadence, they
found 43 of the 47 flares that the 2-minute data show on AU Mic in sector 95. At 20-second
cadence, AltaiPony searches for flares in windows of up to 60 cadences, and in that mode it
does not use the N2 threshold. Hence, N2 cannot be changed there. A flare from a neighboring
star in the same aperture cannot be ruled out, and every result carries that warning.

The answer is kept short and lists the ten flares with the largest equivalent duration. The
full flare table, the detrended light curve, an overview plot and close-ups of the five
largest flares are saved under `~/.flare-mcp/runs/`. The close-ups show the raw flux, the
background and the quality flags, so that an instrumental artifact may be recognized. Each
run also stores a record of every library call, with the arguments passed and the library
defaults in effect.

The first call for a sector searches the archive (11 to 12 seconds), downloads the light
curve and runs the detection (4 to 9 seconds). If the call has not finished within 20
seconds, the default wait, the tool answers with a job id and `get_job` collects the result
later. Asking again for the same light curve with the same settings returns the stored result.

## `test_qpp`

`test_qpp` takes one flare of a 20-second `detect_flares` run and tests it for a stationary
QPP with AFINO. To reach short periods, the 20-second cadence is required. At 2-minute cadence
the shortest resolvable period is 240 seconds, while the bump model of AFINO stops near 300
seconds, so a 2-minute run is refused. lightkurve rereads the light curve of the detection
run with quality bitmask 175 (the default mask of lightkurve 2.0 to 2.5), and the raw PDCSAP
flux goes to AFINO without detrending. AFINO then fits its three models to the power spectrum
of each window: a power law, a power law with a Gaussian bump and a broken power law.

The procedure around the fits is not part of AFINO, and every result declares it. The four
windows follow Joshi et al. (2025): the flare itself, and the same window with its end
extended by one, two and three times half the flare duration. The start and stop of the flare
are the ones AltaiPony found, so the windows may differ from those of a study with its own
flare catalog. One fit passes when the bump model is better than both other models by more
than 10 in BIC, following Inglis et al. (2016), and its period lies within the range the
window can resolve. Since AFINO starts each fit from random guesses, every window is fitted
with five seeds by default. The window is a stationary QPP candidate when every seed passes,
marginal when only some do and inconclusive when none does. A window with fewer than 13
cadences, with a missing cadence or not covered by the light curve is not fitted, and it is
reported as having insufficient data.

The result gives the verdict of the flare, and the period and the width of the spectral peak
for the shortest window with that verdict. An inconclusive flare has no period to report. The
result also lists the BIC differences and the goodness-of-fit probability that AFINO reports
for each fit. Inglis et al. (2016) do not classify a model whose probability is below 0.01.
The server reports that probability and warns when it is low, but it does not apply the rule.
The false-alarm rate of this procedure was not measured here. Hence, a candidate is not a
confirmed QPP. Each fit runs with one thread of the linear-algebra library, so the result
does not depend on the number of processor cores. `test_qpp` runs as a background job, and a
repeated request returns the stored result. A stored result in which some fit failed is
computed again. With five seeds, a job took about 5 seconds on 8 worker processes for each of
the two flares it was checked on.

## `estimate_completeness`

`estimate_completeness` takes the run id of a finished `detect_flares` run, at 20-second or
2-minute cadence, and estimates which flares that detection can find. It adds synthetic flares
to the light curve, runs the same detection again and reports the fraction recovered against
flare amplitude and duration. Each fraction comes with a Wilson interval from astropy at a
confidence level of 0.68269, about one standard deviation. A request runs 48 rounds by default,
and the default limit is 100. Each round adds up to 10 synthetic flares to one copy of the
light curve, and the detection then runs on that copy.

AltaiPony gives the shape of each synthetic flare, the template of Mendoza et al. (2022), and
then detrends and searches each copy with the run's own settings. Its `match_flares` decides
which synthetic flares were recovered. The scatter that amplitudes are measured in, the draws,
the placement of the flares and the bins of the table are flare-mcp's own. AltaiPony has its own
injection and recovery routine (Ilin et al. 2021), but I did not use it. That routine replaces
the error bars with a single constant, and its recovery function runs the detection again with
default thresholds instead of the ones in use.

No synthetic peak is placed within 0.01 days of a flare that the run detected, so recovery is
measured away from detected flares. The reply gives the share of the cleaned cadences that lie
this close to a detected flare. At the smallest amplitudes, a recovery may be a chance overlap
with an unrelated detection. The job always runs in the background. A rough estimate is about
6 seconds for each batch of rounds at 2-minute cadence and 17 seconds at 20-second cadence, on
top of the run without injections and the plot.

## `rank_flare_rates`

`rank_flare_rates` orders a list of stars by their rate of flares with an equivalent duration
at or above a floor that you choose, given in seconds, at a cadence of 20 or 120 seconds. A
ranking covers up to 20 stars and 60 star-sectors by default. For every star-sector it runs the
detection of `detect_flares` and the injection test of `estimate_completeness`, and lightkurve
reads each file as `detect_flares` does.

Whether a sector counts is decided by a 50% test on its synthetic flares. At least 10 scored
injections must have an injected equivalent duration of at least the floor and below twice the
floor, and at least half of those must be recovered. Sectors that fail are left out, so the
rate of a star may describe only its better sectors. The counted flares and the cadences of the
passing sectors are added up into one rate per star, and the stars are ordered from the highest rate down, then
by TIC id. A star without a passing sector is not ranked and is listed apart with the reason.
The count, the observing time, the test, the pooling and the order are flare-mcp's own steps.
So is the median ratio of measured to injected equivalent duration listed with each star, which
is reported only and applied to nothing.

The interval on each rate comes from astropy's `poisson_conf_interval` at one standard
deviation, and it is the counting uncertainty only. Equal rates share a rank. When two stars
with different rates have overlapping intervals, their order alone does not show that the rates
differ. The rate is also not
corrected for flares the search missed. A star-sector whose runs are not stored yet takes about
25 seconds for the detection and the time of the injection test on top, a rough estimate.

## `survey_flares`

`survey_flares` counts flares in the SPOC light curves of a list of stars at one cadence, 20 or
120 seconds, in the sectors you name or in every sector the archive lists. A survey covers up
to 1000 stars and 2000 star-sectors by default. The counts are raw. They are not corrected for
missed flares, and the share of flares the search finds differs from star to star, so they
must not be compared between stars. That comparison is what `rank_flare_rates` is for.

Each star-sector gets the detection of `detect_flares` with its default thresholds, and the
reply shows up to the first 20 stars in the order given. The full tables are `survey.csv`, with
a row for every star-sector, `survey_stars.csv`, with a row for every star, and, when QPP tests
were asked for, `survey_qpp.csv`. Some stars and star-sectors cannot be measured for a reason of
their own, such as a name not resolved, no light curve listed, an unreadable file or a failed
detection. Each of them is a row with its reason. When the archive fails on a star-sector, the
survey goes on with the others, unless three stars in a row fail, and then ends as failed
without tables. The finished star-sectors are kept, and the same call made again tries the
missing ones.

The QPP test is optional. `qpp_flares` sets how many flares of each star-sector go to
`test_qpp`, from 0 by default up to a default limit of 5, and the test needs 20-second cadence
for the reason given under `test_qpp`. The flares with the largest equivalent duration are
tested first. This rule favors long, large flares, and those are the flares whose equivalent
duration the detrending underestimates the most.

The observing time, the flares per day, the count of detections of three cadences or fewer, the
choice of flares for the QPP test and the count of QPP candidates are flare-mcp's own. The
detections of three cadences or fewer may be cosmic rays or noise, and the counts include them.

Each measured star-sector has its detection run id in `survey.csv`. That id can be given to
`estimate_completeness`, and at 20-second cadence to `test_qpp` together with a flare number,
while `detect_flares` called with the same star, sector and cadence returns the stored run.

Run times are rough estimates. The search for a star's sectors takes about 12 seconds, and it
is skipped when every target is a TIC id and one sector is named. Each new detection still
looks up its own file at MAST. A star-sector whose detection is not
stored yet takes about 25 seconds and a stored one about a second, and each QPP test adds the
time that `test_qpp` takes. At 2-minute cadence without QPP tests, 100 stars in one named sector
take about 42 minutes. A survey of 1000 stars in one named sector takes about 7 hours, which is
about 8 calls at the default job time limit of 60 minutes.

Every measured star-sector keeps its downloaded light curve and its detection run, as a
`detect_flares` call does, so that each row can be checked. A download is about 2 MB at
2-minute cadence and 11.5 MB at 20-second cadence, measured on TESS files. The files of the run add about 2.5 MB at
2-minute cadence, measured on two stars of sector 1, and about 6.7 MB at 20-second cadence.
Each QPP test adds about 0.8 MB, measured on AU Mic in sector 27. At 2-minute cadence the
1000-star survey above needs about 5 GB, which is the default disk limit, so the limit has to
be raised before a larger survey. A job that finds the folder at the limit before a new
detection stops, and the same call goes on once space is freed or the limit is raised.

## Jobs and `get_job`

`get_job` reports the state of a job that `detect_flares`, `test_qpp`, `estimate_completeness`,
`rank_flare_rates` or `survey_flares` started, with its result when it is done. The analysis
runs on your own computer and keeps going if the assistant is closed. It uses none of your AI
usage while it runs, so the cheap way is to ask for the result once, later, rather than have the
assistant check again and again.

A job is `starting` or `running` until it ends as `done`, `failed`, `timed_out` or `dead`. The
state `timed_out` means the job stopped at the job time limit, 60 minutes by default. A `dead`
job is one whose worker process ended without recording a result, for example because it was
killed. For a job that did not finish, the reply gives the reason, the name of the job's log
file and the stage that failed when the worker recorded one. Calling the tool again with the
same arguments starts the job again, unless the reason says what to do instead. A ranking or a survey stores each star-sector
as it finishes. When one stops at the time limit, the same call made again goes on from what is
done.

The data folder is `~/.flare-mcp` unless the `FLARE_MCP_HOME` environment variable names
another one. It has a disk limit of 5 GB by default (`FLARE_MCP_MAX_DISK_GB`). That holds on
the order of 1000 star-sectors of a survey at 2-minute cadence and 300 at 20-second cadence
without QPP tests. New work is refused while the folder holds the limit or more, until old runs
or downloads are removed or the limit is raised. The limits on stars, star-sectors, rounds,
seeds, QPP flares, job time and disk can each be changed with an environment variable named
`FLARE_MCP_` plus the setting's name in capitals, such as `FLARE_MCP_JOB_TIME_LIMIT_S`.
Every setting is listed with its default and its allowed range in [Settings](settings.md).

## Arguments

The table lists the arguments of each tool with the server's default settings. The last column
says what happens when an argument is left out, and an argument marked as required has to be
given. The numbers are whole numbers, except for `min_ed`, which may have a fraction.

| Tool | Argument | Values | If left out |
| --- | --- | --- | --- |
| `find_observations` | `target` | a TIC id such as `TIC 441420236`, or a star name | required |
| `detect_flares` | `target` | as for `find_observations` | required |
| `detect_flares` | `sector` | a TESS sector | required |
| `detect_flares` | `cadence` | 20 or 120 (seconds) | required |
| `detect_flares` | `method` | `altaipony` | `altaipony` |
| `detect_flares` | `n1` | 2 to 10 | 3 |
| `detect_flares` | `n2` | 1 to 10, at 2-minute cadence only | 2 |
| `detect_flares` | `n3` | 2 to 30 | 2 at 2-minute cadence, 3 at 20-second cadence |
| `test_qpp` | `run_id` | the run id of a 20-second `detect_flares` run | required |
| `test_qpp` | `flare` | the number of the flare in that run, from 1 | required |
| `test_qpp` | `seeds` | 1 to 10 | 5 |
| `estimate_completeness` | `run_id` | the run id of a `detect_flares` run | required |
| `estimate_completeness` | `rounds` | 1 to 100 | 48 |
| `rank_flare_rates` | `targets` | a list of 1 to 20 stars | required |
| `rank_flare_rates` | `cadence` | 20 or 120 (seconds) | required |
| `rank_flare_rates` | `min_ed` | 0.001 to 1000000 (seconds) | required |
| `rank_flare_rates` | `sectors` | a list of TESS sectors | every sector with a SPOC light curve of the star at this cadence |
| `survey_flares` | `targets` | a list of 1 to 1000 stars | required |
| `survey_flares` | `cadence` | 20 or 120 (seconds) | required |
| `survey_flares` | `sectors` | a list of TESS sectors | every sector with a SPOC light curve of the star at this cadence |
| `survey_flares` | `qpp_flares` | 0 to 5, above 0 at 20-second cadence only | 0 |
| `get_job` | `job_id` | the job id that a tool returned | required |

The upper limits on stars, rounds, seeds and QPP flares are the default limits. They can be changed as
described under "Jobs and `get_job`", each within a fixed range. For a survey, 1000 stars is already
the top of that range.
