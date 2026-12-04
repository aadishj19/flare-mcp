"""The state and start time of a process on macOS, read from macOS's own libproc with ctypes.

macOS has no /proc, where Linux keeps them. libproc's proc_pidinfo with PROC_PIDTBSDINFO fills
struct proc_bsdinfo, which holds the process's state and the time the kernel stamped it with
when it was created. That time is set once and never moves, also when the system clock is
corrected, so it tells a worker apart from a later process that got the same pid. psutil was
not used: its public create_time() on macOS is adjusted when the clock is corrected.

stat() answers "could not tell" (None) on every other system and whenever the library or the
call fails, and "gone" only when the kernel said that there is no such process. A caller must
never read "could not tell" as "gone".
"""

import ctypes
import ctypes.util
import errno
import sys

GONE = "gone"
# From Apple's XNU source: bsd/sys/proc_info.h and bsd/sys/proc.h.
PROC_PIDTBSDINFO = 3
SZOMB = 5  # a zombie: it has exited and waits for its parent to collect it


class _BsdInfo(ctypes.Structure):
    """struct proc_bsdinfo of <sys/proc_info.h>, field for field (uid_t and gid_t are 32 bits,
    MAXCOMLEN is 16)."""

    _fields_ = [
        ("pbi_flags", ctypes.c_uint32),
        ("pbi_status", ctypes.c_uint32),
        ("pbi_xstatus", ctypes.c_uint32),
        ("pbi_pid", ctypes.c_uint32),
        ("pbi_ppid", ctypes.c_uint32),
        ("pbi_uid", ctypes.c_uint32),
        ("pbi_gid", ctypes.c_uint32),
        ("pbi_ruid", ctypes.c_uint32),
        ("pbi_rgid", ctypes.c_uint32),
        ("pbi_svuid", ctypes.c_uint32),
        ("pbi_svgid", ctypes.c_uint32),
        ("rfu_1", ctypes.c_uint32),
        ("pbi_comm", ctypes.c_char * 16),
        ("pbi_name", ctypes.c_char * 32),
        ("pbi_nfiles", ctypes.c_uint32),
        ("pbi_pgid", ctypes.c_uint32),
        ("pbi_pjobc", ctypes.c_uint32),
        ("e_tdev", ctypes.c_uint32),
        ("e_tpgid", ctypes.c_uint32),
        ("pbi_nice", ctypes.c_int32),
        ("pbi_start_tvsec", ctypes.c_uint64),
        ("pbi_start_tvusec", ctypes.c_uint64),
    ]


# The kernel copies exactly this many bytes and refuses a smaller buffer; a wrong layout here
# would read the start time from the wrong place.
assert ctypes.sizeof(_BsdInfo) == 136

_UNLOADED = object()
_proc_pidinfo = _UNLOADED  # the C function once loaded, None if it cannot be


def _load():
    """proc_pidinfo from libproc, loaded on the first call; None if it cannot be loaded. Never
    CDLL(None): that opens the running program itself instead of failing. libSystem, which
    every macOS program loads and which passes libproc's functions on, is the last place tried,
    in case a macOS version has no separate libproc.dylib."""
    global _proc_pidinfo
    if _proc_pidinfo is _UNLOADED:
        function = None
        for name in (ctypes.util.find_library("proc") or "/usr/lib/libproc.dylib", "/usr/lib/libSystem.B.dylib"):
            try:
                function = ctypes.CDLL(name, use_errno=True).proc_pidinfo
                break
            except (OSError, AttributeError):  # no such library, or no such function in it
                continue
        if function is not None:
            function.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_int]
            function.restype = ctypes.c_int
        _proc_pidinfo = function
    return _proc_pidinfo


def stat(pid: int) -> tuple[str, int] | str | None:
    """("R" or "Z", start time in microseconds) for a process, the string GONE when the kernel
    says there is no process ``pid``, or None when this cannot be told: not macOS, no libproc,
    another user's process (EPERM), or any other failure. Any state but a zombie reads as "R".

    The third argument 0 tells the kernel not to look among zombies, so a zombie is answered as
    gone (ESRCH); the zombie state is checked as well only as a safeguard."""
    # ctypes cuts an integer that does not fit a C int down to one without any error, so it would
    # ask about another pid. Such a pid, or one that is not positive, is never passed on.
    if type(pid) is not int or not 1 <= pid <= 2**31 - 1:
        return None
    if sys.platform != "darwin":
        return None
    function = _load()
    if function is None:
        return None
    info = _BsdInfo()
    size = ctypes.sizeof(info)
    ctypes.set_errno(0)  # so that an errno left by an earlier call is never read as this one's
    got = function(pid, PROC_PIDTBSDINFO, 0, ctypes.byref(info), size)
    if got == size:
        state = "Z" if info.pbi_status == SZOMB else "R"
        return state, info.pbi_start_tvsec * 1_000_000 + info.pbi_start_tvusec
    # Apple's wrapper returns 0 for a failed call, with the reason in errno.
    if got == 0 and ctypes.get_errno() == errno.ESRCH:
        return GONE
    return None
