# Settings

flare-mcp is configured with environment variables, which the MCP client passes to the server
when it starts it. In Claude Code they are given with `-e` when the server is added.

```bash
claude mcp add flare-mcp -e FLARE_MCP_MAX_DISK_GB=20 -- uv run --directory /path/to/flare-mcp flare-mcp
```

In a JSON configuration they go under `env`, written as text.

```json
{
  "mcpServers": {
    "flare-mcp": {
      "command": "uv",
      "args": ["run", "--directory", "/path/to/flare-mcp", "flare-mcp"],
      "env": {"FLARE_MCP_MAX_DISK_GB": "20"}
    }
  }
}
```

The server reads the variables of its own process, so a change takes effect when the client
starts the server again. The value of a setting in the table below is a plain number written
with digits. The five settings in seconds, days or GB may have a decimal point, and the others
are whole numbers. A sign or an exponent is not accepted, and a variable that is empty counts
as not set. If a value cannot be used, the server does not start, and its error message names
the variable. A variable with a misspelled name is ignored.

| Variable | What it sets | Default | Allowed |
| --- | --- | --- | --- |
| `FLARE_MCP_INLINE_WAIT_S` | Seconds that `detect_flares` waits for its result before it answers with a job id | 20 | 0 to 600 |
| `FLARE_MCP_JOB_TIME_LIMIT_S` | Seconds after which a running job is stopped as `timed_out` | 3600 | 10 to 604800 |
| `FLARE_MCP_MAX_JOBS` | Jobs that may run at the same time | 2 | 1 to 64 |
| `FLARE_MCP_WORKER_PROCESSES` | Processes that one job may use at the same time for its fits or injection rounds | half the logical processor cores, rounded down, at least 1 and at most 8 | 1 to 256 |
| `FLARE_MCP_MAX_RANK_STARS` | Stars in one `rank_flare_rates` call | 20 | 1 to 1000 |
| `FLARE_MCP_MAX_RANK_PAIRS` | Star-sectors in one ranking | 60 | 1 to 10000 |
| `FLARE_MCP_MAX_SURVEY_STARS` | Stars in one `survey_flares` call | 1000 | 1 to 1000 |
| `FLARE_MCP_MAX_SURVEY_PAIRS` | Star-sectors in one survey | 2000 | 1 to 10000 |
| `FLARE_MCP_MAX_SURVEY_QPP_FLARES` | Largest `qpp_flares` that `survey_flares` accepts | 5 | 0 to 20 |
| `FLARE_MCP_INJECTION_ROUNDS_DEFAULT` | Rounds of `estimate_completeness` when `rounds` is left out, and of every injection test of `rank_flare_rates` | 48 | 1 to 10000 |
| `FLARE_MCP_INJECTION_ROUNDS_MAX` | Largest `rounds` that `estimate_completeness` accepts | 100 | 1 to 10000 |
| `FLARE_MCP_QPP_SEEDS_DEFAULT` | Seeds per window of `test_qpp` when `seeds` is left out, and of every QPP test of `survey_flares` | 5 | 1 to 100 |
| `FLARE_MCP_QPP_SEEDS_MAX` | Largest `seeds` that `test_qpp` accepts | 10 | 1 to 100 |
| `FLARE_MCP_MAX_DISK_GB` | Size of the data folder in GB at or above which new analysis jobs are refused | 5 | 0.01 to 100000 |
| `FLARE_MCP_SEARCH_CACHE_DAYS` | Days for which an archive search is reused, and after which a stored ranking or survey that depends on the archive is made again when it is asked for | 7 | 0 to 365 |
| `FLARE_MCP_ARCHIVE_TIMEOUT_S` | Seconds that a `find_observations` call, the preparation of a `detect_flares` call or one name or sector lookup of a ranking or survey may take before the server gives up. The archive search and the download of a detection are not limited by it | 120 | 5 to 3600 |

`FLARE_MCP_HOME` names the data folder. It takes an absolute path or one that starts with
`~/`, and the default is `~/.flare-mcp`.

The default number of rounds must not be larger than the largest number of rounds, and the
same holds for the seeds. Otherwise the server does not start. The default disk limit holds
about 1000 star-sectors of a survey at 2-minute cadence, so a larger survey may need
`FLARE_MCP_MAX_DISK_GB` raised. A survey that asks for more than 2000 star-sectors needs
`FLARE_MCP_MAX_SURVEY_PAIRS` raised as well. The detection thresholds are not settings. They
are the arguments `n1`, `n2` and `n3` of `detect_flares`, which are listed on the
[tools page](tools.md).
