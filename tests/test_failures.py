"""failures.machine_stop: a failure of the machine, told from an ordinary error."""

import errno
import socket
import ssl

import pytest

from flare_mcp import failures


def _chain(*exceptions: BaseException, link: str = "__cause__") -> BaseException:
    """The first exception, each one linked to the next by ``link``."""
    for outer, inner in zip(exceptions, exceptions[1:]):
        setattr(outer, link, inner)
    return exceptions[0]


def test_a_memory_error_is_a_machine_stop():
    assert failures.machine_stop(MemoryError())


def test_the_machine_errnos_are_the_ones_for_a_machine_out_of_something():
    assert failures.MACHINE_ERRNOS == {errno.ENOSPC, errno.EDQUOT, errno.ENOMEM, errno.EIO, errno.EROFS,
                                       errno.EMFILE, errno.ENFILE}


@pytest.mark.parametrize("code", sorted(failures.MACHINE_ERRNOS), ids=errno.errorcode.get)
def test_an_os_error_with_each_machine_errno_is_a_machine_stop(code):
    assert failures.machine_stop(OSError(code, "text"))


@pytest.mark.parametrize("exc", [OSError(errno.ENOENT, "No such file or directory"), OSError("no errno"),
                                 FileNotFoundError(errno.ENOENT, "gone"), ValueError("/home/someone")],
                         ids=["ENOENT", "errno None", "FileNotFoundError", "ValueError"])
def test_other_errors_are_not_a_machine_stop(exc):
    assert failures.machine_stop(exc) is False
    assert failures.machine_stop(exc, context=True) is False


def test_a_machine_failure_among_the_causes_is_found():
    exc = _chain(RuntimeError("outer"), ValueError("middle"), OSError(errno.ENOSPC, "No space left on device"))
    assert failures.machine_stop(exc)


def test_the_exception_that_matched_is_returned_and_not_an_os_error_before_it():
    memory = MemoryError()
    # requests.ConnectionError is an OSError without an errno, raised from the MemoryError.
    assert failures.machine_exception(_chain(RuntimeError("outer"), ConnectionError("reset"), memory)) is memory
    assert failures.machine_exception(ValueError("plain")) is None


@pytest.mark.parametrize("exc", [ssl.SSLSyscallError(errno.EIO, "EOF occurred in violation of protocol"),
                                 ssl.SSLError(errno.ENOSPC, "x"), socket.gaierror(errno.EIO, "name lookup")],
                         ids=["SSLSyscallError EIO", "SSLError ENOSPC", "gaierror EIO"])
def test_an_ssl_or_name_lookup_error_is_never_a_machine_stop_by_its_errno_but_its_causes_count(exc):
    assert failures.machine_stop(exc) is False
    assert failures.machine_stop(exc, context=True) is False
    full = OSError(errno.ENOSPC, "No space left on device")
    assert failures.machine_exception(_chain(exc, full)) is full


def test_a_machine_failure_only_in_the_context_counts_only_when_asked_for():
    exc = _chain(RuntimeError("outer"), MemoryError(), link="__context__")
    assert failures.machine_stop(exc) is False
    assert failures.machine_stop(exc, context=True)
    # Also when ``raise ... from None`` hides the context.
    exc.__suppress_context__ = True
    assert failures.machine_stop(exc, context=True)


def test_both_links_are_followed_from_one_exception_with_context():
    exc = _chain(RuntimeError("outer"), ValueError("cause"))
    exc.__context__ = OSError(errno.EIO, "Input/output error")
    assert failures.machine_stop(exc) is False
    assert failures.machine_stop(exc, context=True)


def test_a_chain_that_loops_back_on_itself_ends():
    first, second = RuntimeError("first"), ValueError("second")
    _chain(first, second, first)
    _chain(first, second, first, link="__context__")
    assert failures.machine_stop(first) is False
    assert failures.machine_stop(first, context=True) is False


@pytest.mark.parametrize("context", [False, True])
def test_a_memory_error_inside_an_exception_group_is_found(context):
    assert failures.machine_stop(ExceptionGroup("render", [ValueError("other"), MemoryError()]), context=context)


@pytest.mark.parametrize("context", [False, True])
def test_a_full_disk_inside_a_nested_exception_group_is_found(context):
    inner = ExceptionGroup("write", [OSError(errno.ENOSPC, "No space left on device")])
    assert failures.machine_stop(ExceptionGroup("job", [RuntimeError("first"), inner]), context=context)


@pytest.mark.parametrize("context", [False, True])
def test_an_exception_group_of_ordinary_errors_is_not_a_machine_stop(context):
    inner = ExceptionGroup("inner", [OSError("no errno"), KeyError("x")])
    exc = ExceptionGroup("outer", [ValueError("a"), FileNotFoundError(errno.ENOENT, "gone"), inner])
    assert failures.machine_stop(exc, context=context) is False


def test_past_twenty_exceptions_the_answer_is_no():
    # The twentieth exception of a chain is still looked at, the twenty-first no longer.
    within = _chain(*(RuntimeError(str(k)) for k in range(19)), MemoryError())
    beyond = _chain(*(RuntimeError(str(k)) for k in range(20)), MemoryError())
    assert failures.CHAIN_MAX == 20
    assert failures.machine_stop(within)
    assert failures.machine_stop(beyond) is False


def test_with_contexts_a_raise_from_chain_is_still_looked_at_to_its_twentieth_exception():
    # ``raise ... from`` inside ``except`` makes the cause also the context, so each one is
    # reached twice; that must not shorten the chain.
    within = _chain(*(RuntimeError(str(k)) for k in range(19)), MemoryError())
    _chain(*_links(within), link="__context__")
    assert failures.machine_stop(within, context=True)


def _links(exc):
    """``exc`` and the exceptions after it along the causes."""
    found = []
    while exc is not None:
        found.append(exc)
        exc = exc.__cause__
    return found


@pytest.mark.parametrize("context", [False, True])
def test_a_group_that_holds_one_error_many_times_is_given_up_after_a_bounded_amount_of_work(context):
    read = []  # each member the walk takes out of the group

    class CountingGroup(ExceptionGroup):
        @property
        def exceptions(self):
            for member in super().exceptions:
                read.append(member)
                yield member

    error = ValueError("the same one")
    group = CountingGroup("many", [error] * 100_000)
    assert failures.machine_stop(group, context=context) is False
    assert 0 < len(read) <= failures.TAKE_MAX


@pytest.mark.parametrize("context", [False, True])
def test_the_cause_of_a_group_with_many_members_is_still_looked_at(context):
    # The members alone use up the count, so the group's own cause must be looked at before them.
    group = ExceptionGroup("render", [ValueError(str(k)) for k in range(30)])
    group.__cause__ = MemoryError()
    assert failures.machine_stop(group, context=context)
    group.__cause__ = KeyError("x")
    assert failures.machine_stop(group, context=context, also=lambda exc: isinstance(exc, KeyError))


def test_an_error_that_also_says_is_a_machine_stop_along_causes_and_in_groups():
    def also(exc):
        return isinstance(exc, KeyError)

    assert failures.machine_stop(KeyError("x")) is False
    assert failures.machine_stop(KeyError("x"), also=also)
    assert failures.machine_stop(_chain(RuntimeError("outer"), KeyError("x")), also=also)
    assert failures.machine_stop(ExceptionGroup("job", [ValueError("a"), KeyError("x")]), also=also)
    assert failures.machine_stop(ValueError("a"), also=also) is False
