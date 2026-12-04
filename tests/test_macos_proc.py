"""The macOS process check. The layout of the C structure is checked everywhere; the calls into
libproc run only on macOS. A stand-in for the C function shows on any system how each answer of
the kernel is read."""

import ctypes
import errno
import os
import subprocess
import sys
import types

import pytest

from flare_mcp import macos_proc

on_macos = pytest.mark.skipif(sys.platform != "darwin", reason="calls macOS's libproc")


def test_the_structure_has_the_size_and_offsets_of_the_one_in_apples_header():
    assert ctypes.sizeof(macos_proc._BsdInfo) == 136
    assert macos_proc._BsdInfo.pbi_status.offset == 4
    assert macos_proc._BsdInfo.pbi_start_tvsec.offset == 120
    assert macos_proc._BsdInfo.pbi_start_tvusec.offset == 128


@pytest.mark.skipif(sys.platform == "darwin", reason="the answer off macOS")
def test_off_macos_nothing_can_be_told_and_nothing_is_loaded():
    assert macos_proc.stat(os.getpid()) is None
    assert macos_proc._proc_pidinfo is macos_proc._UNLOADED


def _stand_in(answer, status=2, seconds=1_700_000_000, micros=250_000):
    """A replacement for proc_pidinfo that answers as the kernel would: fills the structure and
    returns its size, or returns 0 with errno set to ``answer``."""
    calls = []

    def proc_pidinfo(pid, flavor, arg, buffer, size):
        calls.append((pid, flavor, arg, size))
        if answer == "filled":
            info = buffer._obj  # the structure passed by byref
            info.pbi_status, info.pbi_start_tvsec, info.pbi_start_tvusec = status, seconds, micros
            return size
        if answer:  # a failure that sets no errno leaves it as it was before the call
            ctypes.set_errno(answer)
        return 0

    return proc_pidinfo, calls


@pytest.mark.parametrize(
    ("answer", "status", "expected"),
    [
        ("filled", 2, ("R", 1_700_000_000_250_000)),
        ("filled", macos_proc.SZOMB, ("Z", 1_700_000_000_250_000)),
        (errno.ESRCH, 2, macos_proc.GONE),
        (errno.EPERM, 2, None),  # another user's process: not gone
        (0, 2, None),  # a failure that sets no errno: not gone either
    ],
)
def test_each_answer_of_the_kernel_is_read_as_planned(monkeypatch, answer, status, expected):
    function, calls = _stand_in(answer, status)
    monkeypatch.setattr(macos_proc.sys, "platform", "darwin")
    monkeypatch.setattr(macos_proc, "_proc_pidinfo", function)
    ctypes.set_errno(errno.ESRCH)  # left over from an earlier call: must not count
    assert macos_proc.stat(4321) == expected
    assert calls == [(4321, macos_proc.PROC_PIDTBSDINFO, 0, 136)]


@pytest.mark.parametrize("pid", [0, -1, 2**31, 2**32 + 4321, True, 4321.0], ids=repr)
def test_a_pid_that_is_not_a_positive_c_int_is_never_asked_about(monkeypatch, pid):
    # ctypes would cut 2**32 + 4321 down to 4321 and ask about that process instead.
    function, calls = _stand_in("filled")
    monkeypatch.setattr(macos_proc.sys, "platform", "darwin")
    monkeypatch.setattr(macos_proc, "_proc_pidinfo", function)
    assert macos_proc.stat(pid) is None
    assert calls == []


def _libraries(monkeypatch, present):
    """Pretend to be macOS with only the libraries in ``present`` (name to library); returns the
    list of (name, use_errno) of every library opened."""
    opened = []

    def cdll(name, use_errno=False):
        opened.append((name, use_errno))
        if name not in present:
            raise OSError("no such library")
        return present[name]

    monkeypatch.setattr(macos_proc.sys, "platform", "darwin")
    monkeypatch.setattr(macos_proc, "_proc_pidinfo", macos_proc._UNLOADED)
    monkeypatch.setattr(macos_proc.ctypes, "CDLL", cdll)
    monkeypatch.setattr(macos_proc.ctypes.util, "find_library", lambda name: None)
    return opened


def test_a_library_that_cannot_be_loaded_tells_nothing(monkeypatch):
    opened = _libraries(monkeypatch, {})
    assert macos_proc.stat(os.getpid()) is None
    assert opened == [("/usr/lib/libproc.dylib", True), ("/usr/lib/libSystem.B.dylib", True)]
    assert macos_proc._proc_pidinfo is None  # not tried again on every call
    assert macos_proc.stat(os.getpid()) is None and len(opened) == 2


def test_libsystem_is_used_when_there_is_no_separate_libproc(monkeypatch):
    function, calls = _stand_in("filled")
    opened = _libraries(monkeypatch, {"/usr/lib/libSystem.B.dylib": types.SimpleNamespace(proc_pidinfo=function)})
    assert macos_proc.stat(4321) == ("R", 1_700_000_000_250_000)
    assert opened == [("/usr/lib/libproc.dylib", True), ("/usr/lib/libSystem.B.dylib", True)]
    assert function.restype is ctypes.c_int and len(function.argtypes) == 5


@on_macos
def test_this_process_is_running_and_its_start_time_does_not_change():
    first = macos_proc.stat(os.getpid())
    assert isinstance(first, tuple) and first[0] == "R"
    assert type(first[1]) is int and first[1] > 0
    assert macos_proc.stat(os.getpid()) == first


@on_macos
def test_a_reaped_child_is_gone():
    child = subprocess.Popen(["true"])
    child.wait()
    assert macos_proc.stat(child.pid) == macos_proc.GONE


@on_macos
def test_another_users_process_is_never_taken_for_gone():
    assert macos_proc.stat(1) != macos_proc.GONE  # launchd, run by root
