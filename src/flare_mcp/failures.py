"""Telling a failure of the machine (a full disk, no memory left) from an ordinary error.

A run is stored for good and reused, so a part of it that is missing only because the machine
ran out of something at that moment must fail the job, which can be started again, instead of
being written down as "could not be done". This module imports nothing from the package, so any
module can use it.
"""

import errno
import itertools
from collections import deque
from collections.abc import Callable

# The errno values that say the machine is out of something or cannot write any more, not that
# the code or the input is wrong.
MACHINE_ERRNOS = frozenset({errno.ENOSPC, errno.EDQUOT, errno.ENOMEM, errno.EIO, errno.EROFS, errno.EMFILE,
                            errno.ENFILE})
# At most this many exceptions of a chain are looked at.
CHAIN_MAX = 20
# At most this many exceptions are taken up in all, the ones already looked at included. Twice
# CHAIN_MAX, because with the contexts followed each exception of a ``raise ... from`` chain is
# reached twice, as the cause and as the context of the one before it.
TAKE_MAX = 2 * CHAIN_MAX


def machine_stop(
    exc: BaseException, context: bool = False, *, also: Callable[[BaseException], bool] | None = None
) -> bool:
    """True if ``exc``, or an exception reached from it along its causes (``raise ... from``), is a
    MemoryError or an OSError whose errno is in MACHINE_ERRNOS, or one for which ``also`` (when
    given) answers True. With ``context`` the contexts are followed too (the exception that was
    being handled when another was raised, also one that ``raise ... from None`` hides).

    Only causes by default, because a library may raise an ordinary error while it handles an
    OSError it expected (matplotlib looking for a font, say); a cause is an explicit "because of".
    Each exception is looked at once, so a chain that loops back ends, and at most CHAIN_MAX of
    them: an exception further down a longer chain is not looked at, and the answer is no.

    The members of an exception group are looked at as well, in the same count, because a library
    that runs several steps at once (a task group, say) reports their failures together in one.
    A group's own cause (and context) is looked at before its members.

    Every exception taken up counts toward TAKE_MAX, also one that was already looked at, so the
    work stays small when the same exception is reached many times, as in a group that holds one
    exception many times over: past TAKE_MAX nothing more is taken up, and the answer is no.
    """
    seen: set[int] = set()
    todo: deque[BaseException | None] = deque([exc])
    taken = 0
    while todo and len(seen) < CHAIN_MAX and taken < TAKE_MAX:
        current = todo.popleft()
        if current is None:
            continue
        taken += 1
        if id(current) in seen:
            continue
        seen.add(id(current))
        if isinstance(current, MemoryError):
            return True
        if isinstance(current, OSError) and current.errno in MACHINE_ERRNOS:
            return True
        if also is not None and also(current):
            return True
        # The links before the members: a group with many members would otherwise use up the
        # count before its own cause (a MemoryError the group was raised from, say) is looked at.
        todo.append(current.__cause__)
        if context:
            todo.append(current.__context__)
        if isinstance(current, BaseExceptionGroup):
            # No more members than can still be taken up, so a huge group is never queued whole.
            todo.extend(itertools.islice(current.exceptions, TAKE_MAX - taken))
    return False
