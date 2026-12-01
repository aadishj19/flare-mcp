# flare-mcp

flare-mcp is an MCP server being built so that you can study stellar flares and
quasi-periodic pulsations (QPPs) in TESS light curves by asking an AI assistant, without
writing the analysis pipeline yourself and without the assistant making up the numbers. Every
number is computed by a published library (AltaiPony, AFINO, lightkurve), except a few that
the server works out from a library's output and labels as its own. The first two steps are
in place: give the assistant a star and it lists the TESS light curves that exist for it, and
it can then search one of them for flares.

Before any server code was written, the libraries were checked on real TESS data, and those
checks are written up in [`docs/verification.md`](docs/verification.md). The tools so far are
`find_observations`, `detect_flares` and `get_job`. The QPP test and completeness estimates are
planned but not written yet.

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

`detect_flares` takes a star, a sector and a cadence of 20 or 120 seconds and searches that
SPOC light curve for flares. Every step is a call into a published library. lightkurve reads
the file, removes the cadences flagged by quality bitmask 17087 (the default mask of
lightkurve 2.6.0) and drops cadences without flux or flux uncertainty. AltaiPony then
detrends the PDCSAP flux and finds the flares. The start and stop time, duration, amplitude
and equivalent duration with its error come unchanged from the flare table of AltaiPony.
Three numbers are computed by flare-mcp from the AltaiPony output: the peak time, the peak
signal-to-noise and the number of cadences in the flare. The result marks them as such and
gives the formula for each.

The default settings are the ones scored in `docs/verification.md`. At 2-minute cadence, they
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
curve and runs the detection (4 to 9 seconds). If the work is not done within 20 seconds, the
tool answers with a job id and `get_job` collects the result later. The analysis runs on your
own computer and keeps going if the assistant is closed. It uses none of your AI usage while
it runs, so the cheap way is to ask for the result once, later, rather than have the
assistant check again and again. Asking again for the same light curve with the same settings
returns the stored result.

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

The test server described in `docs/verification.md` worked in Claude Code 2.1.332 and Codex
CLI 0.170.0. Other clients have not been tried.

## Tests

`uv run pytest` runs the tests that need no network. `uv run pytest -m remote` runs the ones
that query MAST.

The test scripts were written with AI assistance and checked by the author.

## Libraries and data

Flare detection uses AltaiPony (Ilin 2021; Ilin et al. 2021) and the QPP test will use
AFINO (Inglis et al. 2015, 2016). The archive is searched with lightkurve (Lightkurve
Collaboration 2018), and the light curves are also read with it. The data are TESS
(Ricker et al. 2015) light curves from the SPOC pipeline (Jenkins et al. 2016), and stars are
identified by their number in the TESS Input Catalog (Stassun et al. 2019). The full
references are in `docs/verification.md`.

## License

MIT, see [LICENSE](LICENSE).
