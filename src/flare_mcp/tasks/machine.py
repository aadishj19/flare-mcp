"""Telling a failed detection or injection test that the machine caused (a full disk, no memory
left) from one that the light curve or the library caused, for the tools that run the tasks of
other tools on many star-sectors. The machine stops the job, which can be started again; the other
kind is written down for that star-sector and the job goes on.

This is not in failures.py, which imports nothing from the package: these functions need
completeness.machine_cause and TaskError, and completeness imports failures through
detectors/altaipony.py, so the two would import each other.
"""

import builtins
import traceback

from flare_mcp.executor import _CLASS_RE, TaskError
from flare_mcp.tasks import completeness


def failure(exc: TaskError, from_rounds: bool = False) -> tuple[list[str], BaseException | None]:
    """The class names on the way from ``exc`` to a MemoryError or OSError in its chain, with that
    exception (completeness.machine_cause), or ([], None) when the machine did not fail.

    ``from_rounds`` says that ``exc`` is a library_failed that came back from a pool process of the
    injection rounds, which has lost its chain: pickling keeps its class and its code, stage and cls,
    and the pool gives it the remote traceback, as text, for its cause. A round raises a
    library_failed only when the machine failed (completeness._pass records the round's own library
    failure in its output), so it is the machine whatever its cls, the class the library raised (a
    ValueError raised while handling a MemoryError, say). The names then end at that class, with no
    exception object to go with it."""
    chain, found = completeness.machine_cause(exc)
    if chain or not from_rounds:
        return chain, found
    return [type(exc).__name__, exc.cls or type(exc).__name__], None


def stop(
    tool: str, exc: TaskError, chain: list[str], found: BaseException | None, tic: int, sector: int
) -> TaskError:
    """The error that stops a job of ``tool`` when a detection or an injection test failed because
    of the machine (failure gives ``chain`` and ``found``), not because of the light curve or the
    library. It gets the code the worker records for such an exception raised directly (worker.py):
    data_folder for an OSError, of any module, unexpected for anything else, with the class at the
    end of the chain and the stage of ``exc``. Without the exception itself (``found`` None), its
    class name is looked up among the builtins. Both texts fit a machine problem, and calling again
    is offered for both. The chain and the traceback go to the job's log, under the tool's name; the
    caller raises the error from ``exc``."""
    print(f"{tool}: TIC {tic} sector {sector} stopped the job: {' <- '.join(chain)}", flush=True)
    traceback.print_exception(exc)
    if found is not None:
        disk = isinstance(found, OSError)
    else:
        named = getattr(builtins, chain[-1], None)
        disk = isinstance(named, type) and issubclass(named, OSError)
    cls = chain[-1] if _CLASS_RE.fullmatch(chain[-1]) else exc.cls
    return TaskError("data_folder" if disk else "unexpected", exc.stage, cls)
