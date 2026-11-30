"""Spike worker: a stand-in for a slow, noisy science job.

Usage: python worker.py <job_dir>

Reads <job_dir>/params.json ({"seconds": N}), prints noise to stdout and
stderr like real science libraries do, sleeps N seconds, draws plot.png,
and writes result.json. status.json records the pid at start and the final
state at the end.
"""

import json
import os
import sys
import time
from pathlib import Path


def write_json(path: Path, data: dict) -> None:
    # Write to a temp file then rename, so a reader never sees half a file.
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2))
    os.replace(tmp, path)


def main() -> None:
    job_dir = Path(sys.argv[1])
    status_path = job_dir / "status.json"
    write_json(status_path, {"state": "running", "pid": os.getpid(), "started": time.time()})

    try:
        seconds = int(json.loads((job_dir / "params.json").read_text())["seconds"])

        # Imitate chatty libraries on both streams.
        for i in range(3):
            print(f"WORKER STDOUT noise line {i}", flush=True)
            print(f"WORKER STDERR noise line {i}", file=sys.stderr, flush=True)

        time.sleep(seconds)

        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np

        x = np.linspace(0, 2 * np.pi, 100)
        fig, ax = plt.subplots(figsize=(3, 2), dpi=80)
        ax.plot(x, np.sin(x * seconds))
        ax.set_title(f"slow_plot seconds={seconds}")
        plot_path = job_dir / "plot.png"
        fig.savefig(plot_path)
        plt.close(fig)
        print("WORKER STDOUT plot saved", flush=True)

        write_json(
            job_dir / "result.json",
            {"summary": f"Slept {seconds}s and drew a sine plot.", "plot_path": str(plot_path)},
        )
        write_json(status_path, {"state": "done", "pid": os.getpid(), "finished": time.time()})
    except Exception as exc:
        print(f"WORKER failed: {exc!r}", file=sys.stderr, flush=True)
        write_json(status_path, {"state": "failed", "pid": os.getpid(), "error": repr(exc)})
        raise


if __name__ == "__main__":
    main()
