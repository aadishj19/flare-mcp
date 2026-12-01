# flare-mcp

flare-mcp is an MCP server being built so that you can study stellar flares and
quasi-periodic pulsations (QPPs) in TESS light curves by asking an AI assistant, without
writing the analysis pipeline yourself and without the assistant making up the numbers. Every
number is computed by a published library (AltaiPony, AFINO, lightkurve). The first step is
in place: give the assistant a star and it lists the TESS light curves that exist for it.

Before any server code was written, the libraries were checked on real TESS data, and those
checks are written up in [`docs/verification.md`](docs/verification.md). The one tool so far
is `find_observations`. Flare detection, the QPP test and completeness estimates are planned
but not written yet.

`find_observations` takes a TIC id such as `TIC 441420236` or a star name such as `AU Mic`,
and lists the TESS light curves of that star with sector, cadence, pipeline, year and file
name. It downloads nothing. A name is looked up in the TESS Input Catalog at MAST and is only
accepted if exactly one star lies within one arcsecond of the position MAST gives for it.
Otherwise the tool asks for the TIC id. Because the match is by position only, a cluster or a
multiple system can come out as one arbitrary member, so for those the TIC id should be given.
Only light curves of that one star are listed, so a neighbour's light curves never appear.
The server will analyse only the SPOC light curves at 20 seconds and 2 minutes.
Full-frame-image products and other pipelines are listed but marked as not analysable. An
archive search takes about ten seconds, so a search that found light curves is kept for seven
days in `~/.flare-mcp`. An empty answer is not kept. The `FLARE_MCP_HOME` environment
variable moves that folder.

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

Flare detection will use AltaiPony (Ilin 2021; Ilin et al. 2021) and the QPP test will use
AFINO (Inglis et al. 2015, 2016). The archive is searched with lightkurve (Lightkurve
Collaboration 2018), and the light curves will also be read with it. The data are TESS
(Ricker et al. 2015) light curves from the SPOC pipeline (Jenkins et al. 2016), and stars are
identified by their number in the TESS Input Catalog (Stassun et al. 2019). The full
references are in `docs/verification.md`.

## Licence

MIT, see [LICENSE](LICENSE).
