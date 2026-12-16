# Tutorial

This page follows one analysis from start to finish. It covers the flares of AU Mic in TESS
sector 27 at 20-second cadence, a QPP test of the largest flare and an injection test of the
detection. The replies shown are the ones the server returned on 7 December 2026 with version
`0.1.0.dev0`, shortened where marked with `[...]`. The assistant receives these texts and
words its own answer from them, so what you read in the chat is the assistant's summary. The
job and run ids depend on the version, so use the ids from your own replies when you repeat
the calls.

## Which light curves exist

A request such as "Which TESS light curves are there for AU Mic" leads the assistant to call
`find_observations(target="AU Mic")`. The reply lists the TESS light curves that the archive
search returns for the star and says which ones the server can analyze.

```text
TIC 441420236: 20 TESS light curves in 3 sectors, 5 of them can be analyzed (SPOC 20 s or 120 s). Sectors with an analyzable light curve: 1, 27, 95.
sector 1, 120 s, SPOC, 2018, analyzable, tess2018206045859-s0001-0000000441420236-0120-s_lc.fits
[...]
sector 27, 20 s, SPOC, 2020, analyzable, tess2020186164531-s0027-0000000441420236-0189-a_fast-lc.fits
sector 27, 120 s, SPOC, 2020, analyzable, tess2020186164531-s0027-0000000441420236-0189-s_lc.fits
[...]
sector 95, 20 s, SPOC, 2025, analyzable, tess2025206162959-s0095-0000000441420236-0292-a_fast-lc.fits
[...]
Warning: 'AU Mic' was matched by position only. MAST turned the name into sky coordinates, and TIC 441420236 is the only catalog star within 1 arcsec of them. For a cluster or a multiple system this can be one arbitrary member, so give the TIC id directly for those.
[...]
```

AU Mic has 20-second light curves in sectors 27 and 95. The warning says that the name was
matched by position only. For a member of a cluster or a multiple system, the TIC id should be
given instead of the name.

## Detecting the flares

The request "Find the flares of AU Mic in sector 27 at 20-second cadence" becomes
`detect_flares(target="AU Mic", sector=27, cadence=20)`. The first call for a light curve
searches the archive and downloads the file. The result was not ready within the default wait
of 20 seconds, so the tool answered with a job id.

```text
Job 82540e8944317067 is running, started 19 s ago. The job runs by itself on this machine and keeps running if the client is closed. Do not call get_job in a loop: check once, or let the user come back to it later. [...] Check once after about a minute with get_job(job_id='82540e8944317067'). [...]
[...]
```

The job was done about a minute after the call, and `get_job(job_id="82540e8944317067")`
returned the result.

```text
AltaiPony found 65 flares in TIC 441420236, sector 27, 20 s cadence, in the 100445 cadences left after cleaning. The 10 with the largest equivalent duration are listed. Run id bae921af31415c15.
flare 54: 2056.817381 to 2056.998862 BTJD, 261.3 min, ampl 0.03018, ED 78.7 +- 0.14 s, peak* 2056.917612, S/N* 72.2, cadences* 783
flare 46: 2053.416210 to 2053.487738 BTJD, 103.0 min, ampl 0.04162, ED 46.02 +- 0.066 s, peak* 2053.429404, S/N* 135, cadences* 310
[...]
```

The run id in the first line names this detection, and `test_qpp` and `estimate_completeness`
take it as their input. The files of the run are in `runs/bae921af31415c15/` of the data
folder, which is `~/.flare-mcp` by default. `flares.csv` holds all 65 flares at full
precision, and `overview.png` is the plot shown with the example on the front page. The
close-up plots of the five largest flares show the raw flux, the background and the quality
flags, so that an instrumental artifact may be recognized. The same call made again returned
the stored run within 2 seconds.

## Testing the largest flare for a QPP

Flare 54 has the largest equivalent duration, 78.7 seconds. The call
`test_qpp(run_id="bae921af31415c15", flare=54)` tests it for a stationary QPP in four windows,
with five seeds for each window. A new test runs as a job, and this one was done within 20
seconds.

```text
test_qpp on flare 54 of run bae921af31415c15 (TIC 441420236): inconclusive, with 5 seeds per window. Run id 5f7ec0209d83f538.
window 0: inconclusive, 0 of 5 seeds pass, no period, BIC0 - BIC1 -0.0 to -0.0, BIC2 - BIC1 from 0.6, bump model fit probability 0.62 to 0.62, 785 cadences
window 1: inconclusive, 0 of 5 seeds pass, no period, BIC0 - BIC1 -5.1 to -5.1, BIC2 - BIC1 from -7.5, bump model fit probability 0.81 to 0.81, 1177 cadences
window 2: inconclusive, 0 of 5 seeds pass, no period, BIC0 - BIC1 -9.6 to -9.6, BIC2 - BIC1 from -6.4, bump model fit probability 0.49 to 0.49, 1569 cadences
window 3: inconclusive, 0 of 5 seeds pass, no period, BIC0 - BIC1 -11.3 to -11.3, BIC2 - BIC1 from -3.6, bump model fit probability 0.43 to 0.43, 1961 cadences
[...]
```

A fit passes when the model with a Gaussian bump is better than both other models by more than
10 in BIC and its period lies within the range the window can resolve. No fit passed in any
window, so the verdict is inconclusive and no period is reported. In the reply, BIC0 - BIC1
compares the plain power law with the bump model, and BIC2 - BIC1 compares the broken power
law with it. BIC0 - BIC1 is zero or negative in every window, which indicates that the bump
did not improve the BIC of the plain power law. An inconclusive verdict does not show that the
flare has no QPP. It only says that no fit met the rule.

![Light curve of flare 54 of AU Mic in sector 27 with the four windows of the QPP test](img/au-mic-s27-flare54-qpp-windows.png)

The four windows of the QPP test on flare 54 of run `bae921af31415c15`, drawn above the PDCSAP
flux, from run `5f7ec0209d83f538`.

## How complete the detection is

The call `estimate_completeness(run_id="bae921af31415c15")` adds synthetic flares to the light
curve and runs the same detection again. With the default of 48 rounds, it placed 480
synthetic flares, and the job took a little under three minutes on a laptop with 8 cores.

```text
estimate_completeness on detect_flares run bae921af31415c15 (TIC 441420236, sector 27, 20 s): 48 rounds, 480 of 480 synthetic flares placed and 480 scored. The table gives the fraction recovered by FWHM and amplitude over scatter. Run id 450404446fc8b42c.
Fraction recovered (recovered/injected) in the amplitude/scatter bins 1-2.3, 2.3-5, 5-10, 10-30:
FWHM 20 s-2 min: 0.00 (0/34), 0.20 (9/44), 0.74 (20/27), 0.92 (44/48)
FWHM 2-7 min: 0.03 (1/30), 0.79 (22/28), 1.00 (13/13), 1.00 (52/52)
FWHM 7-20 min: 0.20 (4/20), 0.73 (16/22), 1.00 (26/26), 1.00 (26/26)
FWHM 20-60 min: 0.10 (3/30), 0.83 (24/29), 1.00 (27/27), 1.00 (24/24)
Scatter 0.0006172 of the flux, flux level 278946 electron / s. 14.3% of the cleaned cadences lie within 0.01 d of a detected flare (from tstart - 0.01 d to tstop + 0.01 d), where no synthetic peak is placed.
[...]
```

Every synthetic flare with an amplitude above five times the scatter and a full width at half
maximum of at least 2 minutes was recovered (168 of 168). Of the shortest flares, with a width
between 20 seconds and 2 minutes, 74% were recovered at 5 to 10 times the scatter and 20% at
2.3 to 5 times. Below 2.3 times the scatter, only 8 of 114 synthetic flares were found, and
some of those 8 may be chance overlaps with an unrelated detection. Hence, the search may miss
most flares this close to the noise, and the 65 detections should not be read as a complete
count at these amplitudes. The fractions hold away from detected flares only, because no
synthetic peak is placed within 0.01 days of a detected flare, and 14.3% of the cleaned
cadences lie that close.

![Fraction of synthetic flares recovered against amplitude over scatter for AU Mic in sector 27](img/au-mic-s27-20s-recovery.png)

Fraction of synthetic flares recovered against amplitude over scatter, for four ranges of the
full width at half maximum, from run `450404446fc8b42c`. The error bars are Wilson intervals
at a confidence level of 0.68269.

## More than one star

For a list of stars, `rank_flare_rates` uses the detection and the injection test of every
star-sector and orders the stars by their rate of flares at or above a floor in equivalent
duration. `survey_flares` returns raw flare counts for up to 1000 stars. Both are described on
the [tools page](tools.md).
