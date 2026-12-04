"""The on-disk layout under FLARE_MCP_HOME, atomic writes, the download lock and the disk cap.

    mast/searches/tic<id>.json   archive searches kept by find_observations
    mast/tess/<product file>     downloaded light curves, each appearing only when complete
    runs/<run id>/               one finished detection, built elsewhere and renamed into place
    jobs/<job id>/               params.json, status.json, result.json and log.txt of one job
    rank/<ranking id>.json       what a rank_flare_rates request has done so far, kept across jobs
    survey/<survey id>/          what a survey_flares request has done so far, kept across jobs

Every function that turns an id or a file name into a path checks it first, so nothing taken
from a request can point outside these folders. The locks are fcntl.flock locks on files, so
they hold across processes, two server instances included.
"""

import errno
import fcntl
import hashlib
import json
import os
import re
import shutil
import tempfile
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path

from flare_mcp.config import load_config
from flare_mcp.validation import validate_job_id, validate_run_id

# SPOC light-curve file names: 2-minute "..-s_lc.fits" and 20-second "..-a_fast-lc.fits".
PRODUCT_RE = re.compile(r"tess[0-9]{13}-s([0-9]{4})-([0-9]{16})-[0-9]{4}-[a-z](?:_lc|_fast-lc)\.fits")
MAX_JSON_BYTES = 5_000_000  # far above any file this server writes; a bigger one is not read


class DiskFull(Exception):
    """The data folder is at its size cap. The message names the setting."""


def write_atomic(path: Path, data: object) -> None:
    """Write JSON to a temporary file and rename it into place, so no partial file is ever seen."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as handle:
            json.dump(data, handle, indent=1)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def read_json(path: Path) -> object | None:
    """The parsed content of a JSON file, or None if it is missing, too big or not valid JSON.
    The caller still has to check the shape."""
    try:
        with open(path, "rb") as handle:
            raw = handle.read(MAX_JSON_BYTES + 1)
        if len(raw) > MAX_JSON_BYTES:
            return None
        return json.loads(raw.decode("utf-8"))
    except (OSError, ValueError, RecursionError):  # UnicodeDecodeError is a ValueError
        return None


def set_matplotlib_dir() -> None:
    """Keep matplotlib's config and font cache inside FLARE_MCP_HOME, unless the user chose a folder.

    lightkurve and astroquery import matplotlib, which otherwise writes under ~/.config and
    ~/.cache. Must run before their first import. If the folder cannot be made, matplotlib
    is left to its own default.
    """
    if os.environ.get("MPLCONFIGDIR"):  # matplotlib also treats an empty value as unset
        return
    folder = load_config().home / "matplotlib"
    try:
        folder.mkdir(parents=True, exist_ok=True)
    except OSError:
        return
    os.environ["MPLCONFIGDIR"] = str(folder)


def jobs_root(home: Path) -> Path:
    return home / "jobs"


def job_dir(home: Path, job_id: str) -> Path:
    return jobs_root(home) / validate_job_id(job_id)


def run_dir(home: Path, run_id: str) -> Path:
    return home / "runs" / validate_run_id(run_id)


def rank_checkpoint(home: Path, rank_run_id: str) -> Path:
    """The checkpoint of a rank_flare_rates request. It lives outside the job folder, which is
    removed when a failed job is started again, and is counted by disk_use_bytes like every file
    under ``home``."""
    return home / "rank" / f"{validate_run_id(rank_run_id)}.json"


def survey_dir(home: Path, survey_run_id: str) -> Path:
    """The folder of what a survey_flares request has done so far (its roster, its finished rows
    and its position). Like a ranking's checkpoint it lives outside the job folder and is counted
    by disk_use_bytes."""
    return home / "survey" / validate_run_id(survey_run_id)


def data_file(home: Path, product: str) -> Path:
    """Where a downloaded SPOC light curve is kept. Only a SPOC file name is accepted."""
    if not isinstance(product, str) or not PRODUCT_RE.fullmatch(product):
        raise ValueError("not a SPOC light-curve file name")
    return home / "mast" / "tess" / product


@contextmanager
def file_lock(path: Path, shared: bool = False) -> Iterator[None]:
    """Hold a lock on ``path`` (created if missing) until the block ends: exclusive for
    writers, shared for readers that only need to see a consistent state."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as handle:
        fcntl.flock(handle, fcntl.LOCK_SH if shared else fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


_TAIL_BLOCK = 1 << 16  # bytes read at a time while looking back for the last newline of a file


def _lines_lock(path: Path) -> Path:
    """The lock of a file of lines: a separate file next to it. Never the file itself, which
    replace_lines renames: a lock held on the old file would not stop a writer of the new one."""
    return path.with_name(f".{path.name}.lock")


def _encoded(lines: Iterable[str]) -> bytes:
    """The lines as UTF-8, each followed by a newline. A line that holds a newline is refused: it
    would be read back as two."""
    out = []
    for text in lines:
        if "\n" in text:
            raise ValueError("a line of a file of lines must not hold a newline")
        out.append(text.encode("utf-8") + b"\n")
    return b"".join(out)


def _complete_length(fd: int) -> int:
    """The length of the open file up to and with its last newline, that is without an unfinished
    last line (0 when it has no newline at all)."""
    end = os.fstat(fd).st_size
    if end == 0 or os.pread(fd, 1, end - 1) == b"\n":
        return end
    while end > 0:
        start = max(0, end - _TAIL_BLOCK)
        cut = os.pread(fd, end - start, start).rfind(b"\n")
        if cut >= 0:
            return start + cut + 1
        end = start
    return 0


def append_line(path: Path, text: str) -> None:
    """Add ``text`` and a newline at the end of the file of lines ``path``, made if missing.

    Under an exclusive hold of a separate lock file (_lines_lock), an unfinished last line is cut
    off first: the bytes after the last newline, which only a writer killed in the middle of its
    write leaves. Then the line and its newline go to the file in one os.write. So the file grows
    by whole lines, and the line after a torn one is never glued to it.

    os.write hands the bytes to the operating system at once (nothing waits in a buffer of this
    process), so a written line survives the writer being killed right after. It is not synced to
    the disk (no fsync, as write_atomic does not either): a power cut can lose the last lines, or
    leave an unfinished one that the next append cuts off. That costs only the work those lines
    record, which the caller does again. A write that stops short (a full disk) raises an OSError,
    and what it wrote is cut off by the next append."""
    data = _encoded([text])
    with file_lock(_lines_lock(path)):
        fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)  # private, as the files of write_atomic
        try:
            keep = _complete_length(fd)
            if keep != os.fstat(fd).st_size:
                os.ftruncate(fd, keep)
            os.lseek(fd, keep, os.SEEK_SET)
            if os.write(fd, data) != len(data):
                raise OSError(errno.ENOSPC, "a line was written only in part")
        finally:
            os.close(fd)


def read_lines(path: Path) -> list[str]:
    """The complete lines of the file of lines ``path`` in order, without their newlines. An
    unfinished last line (see append_line) is left out, and so is a line that is not valid UTF-8,
    which only a damaged file holds. A missing file gives an empty list and makes nothing. The file
    is read under a shared hold of its lock, so an append or a replacement in progress is never seen
    in part. The caller still has to check what each line says."""
    if not path.is_file():
        return []
    with file_lock(_lines_lock(path), shared=True):
        try:
            with open(path, "rb") as handle:
                raw = handle.read()
        except FileNotFoundError:  # removed since the look above
            return []
    lines = []
    for chunk in raw.split(b"\n")[:-1]:  # the last piece is the unfinished line, or empty
        try:
            lines.append(chunk.decode("utf-8"))
        except UnicodeDecodeError:
            continue
    return lines


def replace_lines(path: Path, lines: Iterable[str]) -> None:
    """Make ``lines`` the whole content of the file of lines ``path``: written to a temporary file
    in the same folder and renamed into place, under the exclusive hold of the lock that
    append_line takes, so a replacement and an append never mix. When anything fails, the old file
    stays as it was and the temporary file is removed. The temporary file has a fixed name, which
    only the holder of that lock uses: what a killed writer left there is removed first and the
    file made anew, never opened, so a link left at that name cannot make this write to the file
    it points to."""
    data = _encoded(lines)
    with file_lock(_lines_lock(path)):
        tmp = path.with_name(f".{path.name}.replace")
        tmp.unlink(missing_ok=True)
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
        try:
            # Private, as the files of write_atomic.
            with os.fdopen(os.open(tmp, flags, 0o600), "wb") as handle:
                handle.write(data)
            os.replace(tmp, path)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise


def _download_lock(final: Path) -> Path:
    return final.parent / ".locks" / (final.name + ".lock")


def snapshot_download(final: Path, fetch: Callable[[Path], Path], folder: Path) -> Path:
    """Make sure the shared download ``final`` exists and take a private snapshot of it in
    ``folder``: a hard link (a copy where links are not possible), returned. Both steps run in
    one hold of the file's download lock, the lock that discard_download also takes, so no other
    job can remove or replace the file between them. Reading, checksumming and plotting all use
    the snapshot, so they see one file even if the shared one is replaced afterwards.

    ``fetch(partial)`` is called only if ``final`` is missing, so at most once across all
    processes: it downloads into an empty folder next to ``final`` and returns the finished
    file, which is then renamed to ``final``. That folder has a fixed name, so what a killed
    download left behind is removed by the next one.
    """
    mine = folder / final.name
    mine.unlink(missing_ok=True)
    with file_lock(_download_lock(final)):
        # Cleared even when the file is there: a worker killed after the rename below but before
        # its own cleanup leaves the folder next to a complete file. Only the lock holder uses it.
        partial = final.parent / f".partial-{final.name}"
        shutil.rmtree(partial, ignore_errors=True)
        if not final.is_file():
            partial.mkdir()
            try:
                os.replace(fetch(partial), final)
            finally:
                shutil.rmtree(partial, ignore_errors=True)
        _link_or_copy(final, mine)
    return mine


class DownloadMissing(Exception):
    """The shared download is not there. Deliberately not an OSError, so it is never confused
    with a problem of the job folder (a missing or unwritable folder raises OSError as usual)."""


def snapshot_existing(final: Path, folder: Path) -> Path:
    """A private snapshot in ``folder`` of the shared download ``final``, which must already be
    there: nothing is fetched. Taken in one hold of the file's download lock, as in
    snapshot_download, so the file cannot be removed or replaced while it is linked. Raises
    DownloadMissing when the file is missing (decided under the lock); any OSError is about the
    job folder or the disk, and the caller lets it through."""
    mine = folder / final.name
    mine.unlink(missing_ok=True)
    with file_lock(_download_lock(final)):
        if not final.is_file():
            raise DownloadMissing(final.name)
        _link_or_copy(final, mine)
    return mine


def _link_or_copy(final: Path, mine: Path) -> None:
    """Link ``final`` to ``mine``, or copy it where links are not possible. The caller holds the
    download lock of ``final``."""
    try:
        os.link(final, mine)
    except OSError:
        try:
            shutil.copyfile(final, mine)
        except BaseException:
            mine.unlink(missing_ok=True)  # a partial copy would stay in the job folder
            raise


def discard_download(final: Path, still_bad: Callable[[Path], bool]) -> bool:
    """Remove a downloaded file that was found bad, under its download lock, but only if
    ``still_bad`` says it is still bad there: another job may have just replaced it with a good
    copy. Returns True if the file was removed (or was already gone). An exception out of
    ``still_bad`` propagates, and the file is kept."""
    with file_lock(_download_lock(final)):
        if final.is_file() and not still_bad(final):
            return False
        final.unlink(missing_ok=True)
        return True


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _run_lock(home: Path, run_id: str) -> Path:
    """Held while a run is built (building_run) or discarded (discard_run)."""
    return run_dir(home, run_id).parent / ".locks" / f"{run_id}.lock"


def discard_run(home: Path, run_id: str, name: str) -> None:
    """Remove the file ``name`` of run ``run_id``, the result its readers check, under the lock
    building_run holds, so that no reader takes the run as finished any more. The rest of the
    folder stays until the next build of the run replaces it."""
    with file_lock(_run_lock(home, run_id)):
        (run_dir(home, run_id) / name).unlink(missing_ok=True)


def swap_lock(home: Path, run_id: str) -> Path:
    """Held only while a stale run is swapped for a new one (two renames). A reader that finds
    no run waits on it once, so it never sees the moment between the renames."""
    return run_dir(home, run_id).parent / ".locks" / f"{run_id}.swap"


@contextmanager
def building_run(home: Path, run_id: str, current: Callable[[], object] | None = None) -> Iterator[tuple]:
    """Yield ``(folder, None)``, an empty folder runs/.build-<run id> to write a run into, and
    rename it to runs/<run id> when the block ends without an error. If ``current()`` returns
    something (a finished run that is still valid), yield ``(None, that)`` and build nothing.

    The whole block holds a lock per run id, so one run is computed once even when two jobs
    ask for it, and ``current()`` is asked under that lock. A run already there (one found
    stale) is renamed to runs/.old-<run id>, the new one renamed into place under the swap
    lock, and the old one removed. Both names are fixed, so whatever a killed worker left
    behind is removed by the next build.
    """
    final = run_dir(home, run_id)
    build, old = final.parent / f".build-{run_id}", final.parent / f".old-{run_id}"
    with file_lock(_run_lock(home, run_id)):
        existing = current() if current is not None else None
        if existing is not None:
            yield None, existing
            return
        shutil.rmtree(build, ignore_errors=True)
        shutil.rmtree(old, ignore_errors=True)
        build.mkdir()
        try:
            yield build, None
            with file_lock(swap_lock(home, run_id)):
                if final.exists():
                    os.replace(final, old)
                os.replace(build, final)
        finally:
            shutil.rmtree(build, ignore_errors=True)
            shutil.rmtree(old, ignore_errors=True)


def disk_use_bytes(home: Path) -> int:
    """The size of the files under ``home``, counting a file with several hard links once (a
    killed worker's private link to a download takes no extra disk space)."""
    total, seen = 0, set()
    for folder, _dirs, files in os.walk(home):
        for name in files:
            try:
                info = os.lstat(os.path.join(folder, name))
            except OSError:  # removed while counting
                continue
            # Every file, whatever its link count: a link removed during the scan leaves the
            # other name with a count of 1 by the time the scan reaches it.
            inode = (info.st_dev, info.st_ino)
            if inode in seen:
                continue
            seen.add(inode)
            total += info.st_size
    return total


def check_disk(home: Path, max_gb: float) -> None:
    """Refuse new work when the data folder already holds ``max_gb`` gigabytes or more."""
    used = disk_use_bytes(home)
    if used >= max_gb * 1e9:
        raise DiskFull(
            f"The flare-mcp data folder holds {used / 1e9:.2f} GB, which is at its limit of {max_gb:g} GB "
            "set by FLARE_MCP_MAX_DISK_GB. Remove old runs or downloads from it, or raise that limit, "
            "and call again."
        )
