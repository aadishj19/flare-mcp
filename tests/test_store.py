import contextlib
import fcntl
import json
import os
import subprocess
import sys
import threading
import time

import pytest

from flare_mcp import store
from flare_mcp.validation import InvalidInput

GOOD_ID = "0123456789abcdef"
PRODUCT = "tess2018206045859-s0001-0000000441420236-0120-s_lc.fits"


# ---- atomic writes and reading back ----


def test_write_atomic_leaves_no_partial_file(isolated_home, monkeypatch):
    path = isolated_home / "x" / "out.json"

    def dump_then_fail(data, handle, **kwargs):
        handle.write('{"half": ')
        raise ValueError("disk full")

    monkeypatch.setattr(store.json, "dump", dump_then_fail)
    with pytest.raises(ValueError):
        store.write_atomic(path, {"a": 1})
    assert not path.exists()
    assert list(path.parent.iterdir()) == []


@pytest.mark.parametrize(
    "content",
    [b"", b'{"half": ', b"\xff\xfe not utf-8", b"[" * 100000 + b"]" * 100000, b" " * (store.MAX_JSON_BYTES + 1)],
)
def test_read_json_treats_a_broken_file_as_missing(isolated_home, content):
    path = isolated_home / "f.json"
    isolated_home.mkdir()
    path.write_bytes(content)
    assert store.read_json(path) is None
    assert store.read_json(isolated_home / "missing.json") is None


def test_read_json_reads_a_good_file(isolated_home):
    store.write_atomic(isolated_home / "f.json", {"a": [1, 2]})
    assert store.read_json(isolated_home / "f.json") == {"a": [1, 2]}


# ---- files of lines: appended one at a time, read back whole ----


def test_a_missing_file_of_lines_reads_as_empty_and_the_first_append_makes_it(isolated_home):
    path = isolated_home / "survey" / "rows.jsonl"
    assert store.read_lines(path) == []
    assert not (isolated_home / "survey").exists()  # reading made nothing
    store.append_line(path, '{"a": 1}')
    store.append_line(path, "second")
    assert path.read_bytes() == b'{"a": 1}\nsecond\n'
    assert store.read_lines(path) == ['{"a": 1}', "second"]


@pytest.mark.parametrize(("before", "kept"), [(b"one\ntwo\nthr", b"one\ntwo\n"), (b"half a li", b""),
                                              (b"one\n" + b"x" * 200_000, b"one\n")])
def test_a_torn_tail_is_cut_before_the_next_line_is_written(isolated_home, before, kept):
    # What a job killed in the middle of a write leaves: a last line without its newline. The
    # 200,000-byte tail is longer than one block of the backwards search for the last newline.
    path = isolated_home / "rows.jsonl"
    isolated_home.mkdir()
    path.write_bytes(before)
    assert store.read_lines(path) == kept.decode().splitlines()
    store.append_line(path, "next")
    assert path.read_bytes() == kept + b"next\n"
    assert store.read_lines(path) == [*kept.decode().splitlines(), "next"]


def test_a_line_that_is_not_utf8_is_left_out_and_the_others_are_read(isolated_home):
    path = isolated_home / "rows.jsonl"
    isolated_home.mkdir()
    path.write_bytes(b"one\n\xff\xfe\ntwo\n")
    assert store.read_lines(path) == ["one", "two"]


def test_a_line_holding_a_newline_is_refused_and_nothing_is_written(isolated_home):
    path = isolated_home / "rows.jsonl"
    store.append_line(path, "one")
    with pytest.raises(ValueError, match="newline"):
        store.append_line(path, "two\nthree")
    with pytest.raises(ValueError, match="newline"):
        store.replace_lines(path, ["two", "three\n"])
    assert store.read_lines(path) == ["one"]
    assert sorted(p.name for p in isolated_home.iterdir()) == [".rows.jsonl.lock", "rows.jsonl"]


def test_replace_lines_puts_the_new_lines_in_place_and_appends_go_on_after_them(isolated_home):
    path = isolated_home / "rows.jsonl"
    for text in ("one", "two", "three"):
        store.append_line(path, text)
    store.replace_lines(path, ["one", "three"])
    store.append_line(path, "four")
    assert store.read_lines(path) == ["one", "three", "four"]
    store.replace_lines(path, [])
    assert path.read_bytes() == b"" and store.read_lines(path) == []


def test_replace_lines_leaves_the_old_file_and_no_temporary_file_when_it_fails(isolated_home, monkeypatch):
    path = isolated_home / "rows.jsonl"
    store.append_line(path, "one")
    store.append_line(path, "two")

    def no_rename(src, dst):
        raise OSError("disk full")

    monkeypatch.setattr(store.os, "replace", no_rename)
    with pytest.raises(OSError, match="disk full"):
        store.replace_lines(path, ["new"])
    assert path.read_bytes() == b"one\ntwo\n"
    assert sorted(p.name for p in isolated_home.iterdir()) == [".rows.jsonl.lock", "rows.jsonl"]


KILLED_REPLACER = """
import os, signal, sys
from pathlib import Path
from flare_mcp import store
store.os.replace = lambda src, dst: os.kill(os.getpid(), signal.SIGKILL)  # killed between write and rename
store.replace_lines(Path(sys.argv[1]), ["new"])
"""


def test_the_temporary_file_of_a_killed_replacement_is_reclaimed_by_the_next(isolated_home, tmp_path):
    path = isolated_home / "rows.jsonl"
    store.append_line(path, "one")
    script = tmp_path / "replacer.py"
    script.write_text(KILLED_REPLACER)
    for _ in range(2):
        killed = subprocess.run([sys.executable, str(script), str(path)])
        assert killed.returncode == -9 and path.read_bytes() == b"one\n"
    assert len(list(isolated_home.iterdir())) == 3  # the file, its lock and one temporary file
    store.replace_lines(path, ["two"])
    assert path.read_bytes() == b"two\n"
    assert sorted(p.name for p in isolated_home.iterdir()) == [".rows.jsonl.lock", "rows.jsonl"]


def test_a_link_left_at_the_temporary_name_is_removed_and_the_file_it_points_to_is_not_touched(
        isolated_home, tmp_path):
    path = isolated_home / "rows.jsonl"
    store.append_line(path, "one")
    other = tmp_path / "other.txt"
    other.write_bytes(b"not to be changed\n")
    (isolated_home / ".rows.jsonl.replace").symlink_to(other)
    store.replace_lines(path, ["two"])
    assert other.read_bytes() == b"not to be changed\n"
    assert path.read_bytes() == b"two\n" and not path.is_symlink()
    assert sorted(p.name for p in isolated_home.iterdir()) == [".rows.jsonl.lock", "rows.jsonl"]


def test_the_lines_lock_is_a_separate_file_held_while_a_line_is_written(isolated_home, monkeypatch):
    # The file itself is renamed by replace_lines, so a lock on it would not hold the new file.
    path = isolated_home / "rows.jsonl"
    isolated_home.mkdir()
    held = []
    real_write = os.write

    def write_and_look(fd, data):
        try:
            with open(isolated_home / ".rows.jsonl.lock", "a") as handle:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                fcntl.flock(handle, fcntl.LOCK_UN)
            held.append(False)
        except BlockingIOError:
            held.append(True)
        return real_write(fd, data)

    monkeypatch.setattr(store.os, "write", write_and_look)
    store.append_line(path, "one")
    assert held == [True]


LINE_WRITER = """
import sys
from pathlib import Path
from flare_mcp import store
path, tag, count = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3])
for i in range(count):
    store.append_line(path, f"{tag} {i} " + tag * 20_000)
"""


def test_lines_survive_a_reader_and_another_writer_during_a_write(isolated_home, tmp_path):
    # Two processes append long lines while this one reads: every read gives whole lines only,
    # each writer's lines in its own order, and at the end every line of both.
    path, count = isolated_home / "rows.jsonl", 200
    isolated_home.mkdir()
    script = tmp_path / "writer.py"
    script.write_text(LINE_WRITER)
    writers = [subprocess.Popen([sys.executable, str(script), str(path), tag, str(count)]) for tag in "ab"]

    def check(lines):
        seen = {"a": -1, "b": -1}
        for line in lines:
            tag, number, body = line.split(" ")
            assert body == tag * 20_000 and int(number) == seen[tag] + 1
            seen[tag] += 1
        return seen

    while any(writer.poll() is None for writer in writers):
        check(store.read_lines(path))
    assert [writer.returncode for writer in writers] == [0, 0]
    assert check(store.read_lines(path)) == {"a": count - 1, "b": count - 1}


# ---- matplotlib folder (moved here from observations) ----


def test_matplotlib_dir_goes_under_home(isolated_home, monkeypatch):
    monkeypatch.delenv("MPLCONFIGDIR")
    store.set_matplotlib_dir()
    assert os.environ["MPLCONFIGDIR"] == str(isolated_home / "matplotlib")
    assert (isolated_home / "matplotlib").is_dir()


def test_matplotlib_dir_chosen_by_the_user_is_kept(isolated_home, tmp_path):
    os.environ["MPLCONFIGDIR"] = str(tmp_path / "mine")
    store.set_matplotlib_dir()
    assert os.environ["MPLCONFIGDIR"] == str(tmp_path / "mine")


def test_matplotlib_dir_skipped_when_home_cannot_be_made(isolated_home, monkeypatch):
    monkeypatch.delenv("MPLCONFIGDIR")
    isolated_home.write_text("")
    store.set_matplotlib_dir()
    assert "MPLCONFIGDIR" not in os.environ


# ---- ids and names become paths only after a check ----


@pytest.mark.parametrize("bad", ["../0123456789abc", "0123456789ABCDEF", "..", "", "/tmp/x", None, 5])
def test_id_paths_are_checked(isolated_home, bad):
    with pytest.raises(InvalidInput):
        store.job_dir(isolated_home, bad)
    with pytest.raises(InvalidInput):
        store.run_dir(isolated_home, bad)
    with pytest.raises(InvalidInput):
        store.survey_dir(isolated_home, bad)


def test_id_paths(isolated_home):
    assert store.job_dir(isolated_home, GOOD_ID) == isolated_home / "jobs" / GOOD_ID
    assert store.run_dir(isolated_home, GOOD_ID) == isolated_home / "runs" / GOOD_ID
    assert store.survey_dir(isolated_home, GOOD_ID) == isolated_home / "survey" / GOOD_ID


@pytest.mark.parametrize(
    "bad",
    ["../" + PRODUCT, "x/" + PRODUCT, PRODUCT + ".gz", "hlsp_qlp_tess_ffi_s0027_llc.fits", "", None, "tess.fits"],
)
def test_data_file_accepts_only_spoc_names(isolated_home, bad):
    with pytest.raises(ValueError):
        store.data_file(isolated_home, bad)


def test_data_file(isolated_home):
    assert store.data_file(isolated_home, PRODUCT) == isolated_home / "mast" / "tess" / PRODUCT
    fast = "tess2020186164531-s0027-0000000441420236-0189-a_fast-lc.fits"
    assert store.data_file(isolated_home, fast).name == fast


# ---- downloads: one at a time, and only complete files ----


def _no_download(folder):
    raise AssertionError("the file is in place: nothing should be downloaded")


def test_snapshot_download_moves_a_complete_file_into_place_and_links_it(isolated_home, tmp_path):
    final = isolated_home / "mast" / "tess" / PRODUCT
    seen = []

    def fetch(folder):
        seen.append(folder)
        assert not final.exists()  # nothing appears under the final name during the download
        out = folder / PRODUCT
        out.write_bytes(b"data")
        return out

    mine = store.snapshot_download(final, fetch, tmp_path)
    assert final.read_bytes() == b"data"
    assert mine == tmp_path / PRODUCT and mine.read_bytes() == b"data"
    assert os.stat(mine).st_ino == os.stat(final).st_ino  # a hard link, not a copy
    assert not seen[0].exists()  # the partial folder is removed
    store.snapshot_download(final, fetch, tmp_path)  # already there: no second download
    assert len(seen) == 1


def test_a_failed_download_leaves_nothing_behind(isolated_home, tmp_path):
    final = isolated_home / "mast" / "tess" / PRODUCT

    def fetch(folder):
        (folder / PRODUCT).write_bytes(b"da")
        raise ConnectionError

    with pytest.raises(ConnectionError):
        store.snapshot_download(final, fetch, tmp_path)
    assert not final.exists()
    assert [p.name for p in final.parent.iterdir()] == [".locks"]
    assert not (tmp_path / PRODUCT).exists()


def test_two_threads_download_once(isolated_home, tmp_path):
    final = isolated_home / "mast" / "tess" / PRODUCT
    calls = []

    def slow_fetch(folder):
        calls.append(1)
        time.sleep(0.5)
        (folder / PRODUCT).write_bytes(b"data")
        return folder / PRODUCT

    jobs = [tmp_path / "a", tmp_path / "b"]
    for job in jobs:
        job.mkdir()
    threads = [threading.Thread(target=store.snapshot_download, args=(final, slow_fetch, job)) for job in jobs]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert calls == [1]
    assert [(job / PRODUCT).read_bytes() for job in jobs] == [b"data", b"data"]


LOCK_HOLDER = """
import sys, time
from pathlib import Path
from flare_mcp import store
final, job = Path(sys.argv[1]), Path(sys.argv[2])
def fetch(folder):
    print("FETCHING", flush=True)
    time.sleep(1.5)
    (folder / final.name).write_bytes(b"from the other process")
    return folder / final.name
store.snapshot_download(final, fetch, job)
"""


def test_the_download_lock_holds_across_processes(isolated_home, tmp_path):
    final = isolated_home / "mast" / "tess" / PRODUCT
    script = tmp_path / "holder.py"
    script.write_text(LOCK_HOLDER)
    theirs, ours = tmp_path / "theirs", tmp_path / "ours"
    theirs.mkdir()
    ours.mkdir()
    other = subprocess.Popen([sys.executable, str(script), str(final), str(theirs)], stdout=subprocess.PIPE, text=True)
    try:
        assert other.stdout.readline().strip() == "FETCHING"  # the other process holds the lock
        mine = []
        snapshot = store.snapshot_download(final, lambda folder: mine.append(1) or folder / "never", ours)
        assert other.wait(timeout=30) == 0
    finally:
        other.kill()
    assert mine == []  # waited for the other process, then found its file
    assert final.read_bytes() == snapshot.read_bytes() == b"from the other process"


# ---- snapshots of a file that must already be there (test_qpp) ----


def test_snapshot_existing_links_the_file_and_never_downloads(isolated_home, tmp_path):
    final = isolated_home / "mast" / "tess" / PRODUCT
    final.parent.mkdir(parents=True)
    final.write_bytes(b"first")
    mine = store.snapshot_existing(final, tmp_path)
    assert mine == tmp_path / PRODUCT and os.stat(mine).st_ino == os.stat(final).st_ino
    store.discard_download(final, lambda path: True)
    final.write_bytes(b"second")
    assert mine.read_bytes() == b"first"  # the snapshot outlives a replacement


def test_snapshot_existing_of_a_missing_file_raises_and_leaves_nothing(isolated_home, tmp_path):
    final = isolated_home / "mast" / "tess" / PRODUCT
    job = tmp_path / "job"
    job.mkdir()
    (job / PRODUCT).write_bytes(b"a leftover of an earlier attempt")
    with pytest.raises(store.DownloadMissing):
        store.snapshot_existing(final, job)
    assert not issubclass(store.DownloadMissing, OSError)  # never mistaken for a job-folder problem
    assert list(job.iterdir()) == []
    assert not final.exists() and [p.name for p in final.parent.iterdir()] == [".locks"]  # no partial folder


def test_snapshot_existing_into_a_missing_job_folder_is_an_os_error_not_a_missing_download(isolated_home, tmp_path):
    final = isolated_home / "mast" / "tess" / PRODUCT
    final.parent.mkdir(parents=True)
    final.write_bytes(b"the download is there")
    with pytest.raises(OSError) as caught:
        store.snapshot_existing(final, tmp_path / "no such job folder")
    assert not isinstance(caught.value, store.DownloadMissing)
    assert final.read_bytes() == b"the download is there"


def test_snapshot_existing_links_before_it_releases_the_download_lock(isolated_home, tmp_path, monkeypatch):
    # Another job takes the download lock the moment ours is released and replaces the file.
    # The snapshot must already be taken by then: it is the file as it was under our hold.
    final = isolated_home / "mast" / "tess" / PRODUCT
    final.parent.mkdir(parents=True)
    final.write_bytes(b"first")
    real_lock = store.file_lock

    @contextlib.contextmanager
    def then_replaced(path, shared=False):
        with real_lock(path, shared):
            yield
        if path == store._download_lock(final):
            with real_lock(path):
                fresh = final.parent / "fresh"
                fresh.write_bytes(b"second")
                os.replace(fresh, final)

    monkeypatch.setattr(store, "file_lock", then_replaced)
    mine = store.snapshot_existing(final, tmp_path)
    assert final.read_bytes() == b"second"  # the replacement did happen
    assert mine.read_bytes() == b"first"


def test_snapshot_existing_waits_for_a_download_in_progress(isolated_home, tmp_path):
    # Under the download lock: a file being downloaded by another process is found once it is
    # complete, never missing half-way and never a partial file.
    final = isolated_home / "mast" / "tess" / PRODUCT
    script = tmp_path / "holder.py"
    script.write_text(LOCK_HOLDER)
    theirs, ours = tmp_path / "theirs", tmp_path / "ours"
    theirs.mkdir()
    ours.mkdir()
    other = subprocess.Popen([sys.executable, str(script), str(final), str(theirs)], stdout=subprocess.PIPE, text=True)
    try:
        assert other.stdout.readline().strip() == "FETCHING"
        snapshot = store.snapshot_existing(final, ours)
        assert other.wait(timeout=60) == 0
    finally:
        other.kill()
    assert snapshot.read_bytes() == b"from the other process"


# ---- run folders ----


def _visible(folder):
    return sorted(p.name for p in folder.iterdir() if p.name != ".locks")


def test_a_run_folder_appears_only_when_placed(isolated_home):
    final = store.run_dir(isolated_home, GOOD_ID)
    with store.building_run(isolated_home, GOOD_ID) as (build, existing):
        assert existing is None
        (build / "result.json").write_text("{}")
        assert not final.exists()
        assert build == final.parent / f".build-{GOOD_ID}"
    assert (final / "result.json").read_text() == "{}"
    assert not build.exists()


def test_a_current_run_is_not_rebuilt(isolated_home):
    asked = []

    def current():
        asked.append(1)
        return {"the": "run"}

    with store.building_run(isolated_home, GOOD_ID, current) as (build, existing):
        assert (build, existing) == (None, {"the": "run"})
    assert asked == [1]
    assert not store.run_dir(isolated_home, GOOD_ID).exists()


def test_a_failed_build_places_nothing(isolated_home):
    with pytest.raises(ValueError):
        with store.building_run(isolated_home, GOOD_ID) as (build, _):
            (build / "result.json").write_text("{}")
            raise ValueError
    assert _visible(store.run_dir(isolated_home, GOOD_ID).parent) == []


def test_placing_a_run_replaces_a_stale_one(isolated_home):
    for text in ("old", "new"):
        with store.building_run(isolated_home, GOOD_ID) as (build, _):
            (build / "result.json").write_text(text)
    final = store.run_dir(isolated_home, GOOD_ID)
    assert (final / "result.json").read_text() == "new"
    assert _visible(final.parent) == [GOOD_ID]  # nothing left aside


def test_discarding_a_run_removes_only_its_result_and_under_the_build_lock(isolated_home, monkeypatch):
    """The rest of the folder stays until the next build replaces it, and the file is removed while
    the lock building_run holds is held: another hold of it is refused at that moment."""
    import fcntl

    final = store.run_dir(isolated_home, GOOD_ID)
    with store.building_run(isolated_home, GOOD_ID) as (build, _):
        (build / "result.json").write_text("{}")
        (build / "ranking.csv").write_text("x")
    held = []
    real_unlink = store.Path.unlink

    def unlink(path, *args, **kwargs):
        with open(store._run_lock(isolated_home, GOOD_ID), "a") as handle:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                held.append(path.name)
            else:
                fcntl.flock(handle, fcntl.LOCK_UN)
        return real_unlink(path, *args, **kwargs)

    monkeypatch.setattr(store.Path, "unlink", unlink)
    store.discard_run(isolated_home, GOOD_ID, "result.json")
    assert held == ["result.json"]
    assert sorted(p.name for p in final.iterdir()) == ["ranking.csv"]


@pytest.mark.parametrize("with_run", [False, True])
def test_leftovers_of_a_killed_build_are_removed_by_the_next(isolated_home, with_run):
    runs = store.run_dir(isolated_home, GOOD_ID).parent
    if with_run:  # a rebuild over an existing (stale) run
        with store.building_run(isolated_home, GOOD_ID) as (build, _):
            (build / "result.json").write_text("stale")
    for name in (f".build-{GOOD_ID}", f".old-{GOOD_ID}"):
        (runs / name).mkdir(parents=True)
        (runs / name / "half.csv").write_text("x")
    with store.building_run(isolated_home, GOOD_ID) as (build, _):
        assert list(build.iterdir()) == []
        (build / "result.json").write_text("{}")
    assert _visible(runs) == [GOOD_ID]
    assert (runs / GOOD_ID / "result.json").read_text() == "{}"


def test_a_partial_download_of_a_killed_worker_is_removed_by_the_next(isolated_home, tmp_path):
    final = isolated_home / "mast" / "tess" / PRODUCT
    partial = final.parent / f".partial-{PRODUCT}"
    partial.mkdir(parents=True)
    (partial / PRODUCT).write_bytes(b"half")

    def fetch(folder):
        assert folder == partial and list(folder.iterdir()) == []
        (folder / PRODUCT).write_bytes(b"whole")
        return folder / PRODUCT

    store.snapshot_download(final, fetch, tmp_path)
    assert final.read_bytes() == b"whole"
    assert _visible(final.parent) == [PRODUCT]


def test_a_partial_folder_left_next_to_a_complete_file_is_removed_without_a_download(isolated_home, tmp_path):
    # A worker killed after the rename but before its own cleanup leaves both behind.
    final = isolated_home / "mast" / "tess" / PRODUCT
    final.parent.mkdir(parents=True)
    final.write_bytes(b"whole")
    partial = final.parent / f".partial-{PRODUCT}"
    partial.mkdir()
    (partial / "stray").write_bytes(b"left behind")
    mine = store.snapshot_download(final, _no_download, tmp_path)
    assert not partial.exists()
    assert _visible(final.parent) == [PRODUCT]
    assert mine.read_bytes() == b"whole"


def test_discard_download_removes_only_a_file_that_is_still_broken(isolated_home):
    final = isolated_home / "mast" / "tess" / PRODUCT
    final.parent.mkdir(parents=True)
    final.write_bytes(b"repaired by another job")
    assert store.discard_download(final, lambda path: False) is False
    assert final.exists()
    assert store.discard_download(final, lambda path: True) is True
    assert not final.exists()


def test_a_snapshot_is_the_same_file_and_survives_a_replacement(isolated_home, tmp_path):
    final = isolated_home / "mast" / "tess" / PRODUCT
    final.parent.mkdir(parents=True)
    final.write_bytes(b"first")
    mine = store.snapshot_download(final, _no_download, tmp_path)
    store.discard_download(final, lambda path: True)
    final.write_bytes(b"second")
    assert mine.read_bytes() == b"first"


@pytest.mark.parametrize("snapshot", [
    lambda final, job: store.snapshot_download(final, _no_download, job),
    store.snapshot_existing,
], ids=["snapshot_download", "snapshot_existing"])
def test_a_snapshot_copy_that_fails_partway_leaves_nothing_in_the_job_folder(isolated_home, tmp_path, monkeypatch,
                                                                             snapshot):
    final = isolated_home / "mast" / "tess" / PRODUCT
    final.parent.mkdir(parents=True)
    final.write_bytes(b"the whole file")
    job = tmp_path / "job"
    job.mkdir()

    def no_link(src, dst):
        raise OSError("hard links not supported here")

    def partial(src, dst):
        with open(dst, "wb") as handle:
            handle.write(b"the wh")
        raise OSError("disk full")

    monkeypatch.setattr(store.os, "link", no_link)
    monkeypatch.setattr(store.shutil, "copyfile", partial)
    with pytest.raises(OSError, match="disk full"):
        snapshot(final, job)
    assert list(job.iterdir()) == []
    assert final.read_bytes() == b"the whole file"


REBUILDER = """
import sys, time
from pathlib import Path
from flare_mcp import store
home, rid, seconds = Path(sys.argv[1]), sys.argv[2], float(sys.argv[3])
ends, count = time.monotonic() + seconds, 0
while time.monotonic() < ends:
    with store.building_run(home, rid) as (build, _):
        (build / "result.json").write_text(str(count))
    count += 1
print(count)
"""


def test_a_reader_never_sees_a_run_missing_while_it_is_replaced(isolated_home, tmp_path):
    with store.building_run(isolated_home, GOOD_ID) as (build, _):
        (build / "result.json").write_text("first")
    script = tmp_path / "rebuilder.py"
    script.write_text(REBUILDER)
    rebuilder = subprocess.Popen(
        [sys.executable, str(script), str(isolated_home), GOOD_ID, "2"], stdout=subprocess.PIPE, text=True
    )
    result = store.run_dir(isolated_home, GOOD_ID) / "result.json"
    reads = 0
    while rebuilder.poll() is None:
        # What find_run does: one more look under the swap lock when the run seems missing.
        if not result.exists():
            with store.file_lock(store.swap_lock(isolated_home, GOOD_ID), shared=True):
                assert result.exists()
        reads += 1
    assert int(rebuilder.communicate()[0]) > 50 and reads > 50


# ---- disk cap ----


def test_disk_cap(isolated_home):
    (isolated_home / "mast").mkdir(parents=True)
    (isolated_home / "mast" / "big").write_bytes(b"x" * 20_000_000)
    assert store.disk_use_bytes(isolated_home) == 20_000_000
    store.check_disk(isolated_home, 0.03)  # 20 MB is under 30 MB
    with pytest.raises(store.DiskFull) as caught:
        store.check_disk(isolated_home, 0.02)  # at the limit
    message = str(caught.value)
    assert "FLARE_MCP_MAX_DISK_GB" in message and "0.02 GB" in message
    assert str(isolated_home) not in message
    json.dumps(message)


def test_disk_use_counts_a_hard_linked_file_once_and_separate_files_each(isolated_home):
    (isolated_home / "a").mkdir(parents=True)
    (isolated_home / "b").mkdir()
    (isolated_home / "a" / "one").write_bytes(b"x" * 1000)
    os.link(isolated_home / "a" / "one", isolated_home / "b" / "one")  # one file, two names
    assert store.disk_use_bytes(isolated_home) == 1000
    (isolated_home / "b" / "two").write_bytes(b"x" * 1000)  # a separate file of the same size
    assert store.disk_use_bytes(isolated_home) == 2000


def test_a_link_removed_during_the_scan_is_not_counted_twice(isolated_home, monkeypatch):
    # The scan counts one name while two exist; the worker then removes that name, so the other
    # one has a link count of 1 when the scan reaches it.
    (isolated_home / "a").mkdir(parents=True)
    (isolated_home / "b").mkdir()
    (isolated_home / "a" / "one").write_bytes(b"x" * 1000)
    os.link(isolated_home / "a" / "one", isolated_home / "b" / "one")
    real_lstat, removed = os.lstat, []

    def lstat_then_remove(path, *args, **kwargs):
        info = real_lstat(path, *args, **kwargs)
        if not removed and os.path.basename(path) == "one":
            assert info.st_nlink == 2
            os.unlink(path)
            removed.append(path)
        return info

    monkeypatch.setattr(store.os, "lstat", lstat_then_remove)
    assert store.disk_use_bytes(isolated_home) == 1000
    assert len(removed) == 1


def test_a_killed_workers_leftover_link_does_not_push_the_home_over_the_cap(isolated_home):
    # A worker killed outright leaves its private link to the download in its job folder.
    download = isolated_home / "mast" / "tess" / PRODUCT
    download.parent.mkdir(parents=True)
    download.write_bytes(b"x" * 1_000_000)
    job = store.job_dir(isolated_home, GOOD_ID)
    job.mkdir(parents=True)
    os.link(download, job / PRODUCT)
    store.check_disk(isolated_home, 0.0015)  # 1 MB on disk is under 1.5 MB, though named twice
