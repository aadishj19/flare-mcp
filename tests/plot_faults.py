"""The errors the plot-failure tests of the four tools raise from inside a plot.

A failure of the machine (failures.machine_stop) must fail the task and store nothing, so that the
job can be run again; any other error must still give a warning and a run stored without that
figure. Each parameter makes a new exception, so a test can check that the task raises that very
one."""

import errno

import pytest


def _linked(outer: BaseException, link: str, inner: BaseException) -> BaseException:
    setattr(outer, link, inner)
    return outer


MACHINE = [
    pytest.param(lambda: OSError(errno.ENOSPC, "No space left on device"), id="ENOSPC"),
    pytest.param(MemoryError, id="MemoryError"),
    # As matplotlib raises it when TeX cannot be started (texmanager.py: RuntimeError from OSError).
    pytest.param(lambda: _linked(RuntimeError("/home/someone/tex"), "__cause__",
                                 OSError(errno.ENOMEM, "Cannot allocate memory")), id="cause-ENOMEM"),
]

ORDINARY = [
    pytest.param(lambda: ValueError("/home/someone/fonts"), id="ValueError"),
    pytest.param(lambda: OSError(errno.ENOENT, "No such file or directory"), id="ENOENT"),
    # Raised while another error was being handled, not because of it: only a cause counts.
    pytest.param(lambda: _linked(RuntimeError("/home/someone/tex"), "__context__",
                                 OSError(errno.ENOSPC, "No space left on device")), id="context-ENOSPC"),
]
