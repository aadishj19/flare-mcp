"""Telling a failure of the machine (a full disk, no memory left) from an ordinary error.

A run is stored for good and reused, so a part of it that is missing only because the machine
ran out of something at that moment must fail the job, which can be started again, instead of
being written down as "could not be done". This module imports nothing from the package, so any
module can use it.
"""

import errno

# The errno values that say the machine is out of something or cannot write any more, not that
# the code or the input is wrong.
MACHINE_ERRNOS = frozenset({errno.ENOSPC, errno.EDQUOT, errno.ENOMEM, errno.EIO, errno.EROFS, errno.EMFILE,
                            errno.ENFILE})
# At most this many exceptions of a chain are looked at.
CHAIN_MAX = 20


def machine_stop(exc: BaseException, context: bool = False) -> bool:
    """True if ``exc``, or an exception reached from it along its causes (``raise ... from``), is a
    MemoryError or an OSError whose errno is in MACHINE_ERRNOS. With ``context`` the contexts are
    followed too (the exception that was being handled when another was raised, also one that
    ``raise ... from None`` hides).

    Only causes by default, because a library may raise an ordinary error while it handles an
    OSError it expected (matplotlib looking for a font, say); a cause is an explicit "because of".
    Each exception is looked at once, so a chain that loops back ends, and at most CHAIN_MAX of
    them: an exception further down a longer chain is not looked at, and the answer is no.

    The members of an exception group are looked at as well, in the same count, because a library
    that runs several steps at once (a task group, say) reports their failures together in one.
    """
    seen: set[int] = set()
    todo: list[BaseException | None] = [exc]
    while todo and len(seen) < CHAIN_MAX:
        current = todo.pop(0)
        if current is None or id(current) in seen:
            continue
        seen.add(id(current))
        if isinstance(current, MemoryError):
            return True
        if isinstance(current, OSError) and current.errno in MACHINE_ERRNOS:
            return True
        if isinstance(current, BaseExceptionGroup):
            todo.extend(current.exceptions)
        todo.append(current.__cause__)
        if context:
            todo.append(current.__context__)
    return False
