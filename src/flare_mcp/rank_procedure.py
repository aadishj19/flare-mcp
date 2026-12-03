"""The parts of rank_flare_rates that are flare-mcp's own and not a library call.

The flares and their measured equivalent duration (ed_rec) come from AltaiPony's search in the
detect_flares run of each star and sector, whether a synthetic flare was found is AltaiPony's
match_flares in the estimate_completeness run, and the interval on each rate is astropy's. The
count above the floor, the observing time, the 50% test, the adding up of sectors, the order of
the stars, the ED ratio and the hint of the floors that were tested are flare-mcp's own, and this
module holds all of them. DECLARATION states every step in full; it is copied into every
result.json and provenance.json. The reply the client sees shows SHORT, one line per step, and
points to provenance.json for the full text. procedure() holds every setting and goes into the
ranking's run id, so a change of any of them gives a new ranking.

Everything here is pure: no file access and nothing from flare_mcp.tasks, so the numbers can be
tested on hand-written rows. Rows arrive as csv.DictReader gives them from flares.csv and
injections.csv: every value is text, booleans are the texts True and False, and an undefined cell
is an empty string. No number is rounded here; the reply rounds what it shows.
"""

import math
import re
import statistics
from bisect import bisect_left
from fractions import Fraction
from functools import cmp_to_key

DAY_S = 86400.0
CADENCES = (20, 120)
REVISION = 1
# The band of the 50% test is [min_ed, BAND_FACTOR x min_ed).
BAND_FACTOR = 2.0
MIN_BAND_INJECTIONS = 10
MIN_FRACTION = 0.5
INTERVAL = "frequentist-confidence"
SIGMA = 1
POISSON_INTERVAL = "astropy.stats.poisson_conf_interval"

# The columns this module reads; the task checks that the stored tables have them.
FLARE_COLUMNS_READ = ("ed_rec",)
INJECTION_COLUMNS_READ = ("scored", "recovered", "ed_inj_s", "det_ed_rec")

# The status of a sector that was measured. A sector that could not be measured has the reason as
# its status (sector_cannot).
PASSES = "passes"
NOT_TESTED = "not tested at this size"
UNDER = f"under {MIN_FRACTION:.0%} recovery"
MEASURED_STATUSES = (PASSES, NOT_TESTED, UNDER)
# The reasons of a star the task gives without a sector to measure.
NO_LIGHT_CURVE = "no SPOC light curve at this cadence"
NOT_RESOLVED = "name not resolved"

SECTOR_KEYS = (
    "status",
    "flares_total",
    "flares_above",
    "flares_without_ed",
    "cadences",
    "band_injected",
    "band_matched",
    "floors_tested_s",
    "ratios",
)
STAR_KEYS = (
    "comparable",
    "sectors_used",
    "sectors_total",
    "flares_above",
    "cadences",
    "observing_days",
    "rate_per_day",
    "rate_low",
    "rate_high",
    "band_injected",
    "band_matched",
    "ed_ratio_median",
    "reason",
)

# MIN_FRACTION as a fraction of whole numbers, so the test compares integers only.
_PASS = Fraction(MIN_FRACTION)
# A number cell as Python's csv writer gives a float (repr), or an integer: ASCII digits only, and
# nan or inf (any case) for a value that is not finite. The fraction is one optional group, so a
# long run of digits is matched in one pass; a cell longer than NUMBER_CELL_MAX is refused before.
_NUMBER_RE = re.compile(r"[+-]?(?:(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?|nan|inf|infinity)",
                        re.IGNORECASE | re.ASCII)
NUMBER_CELL_MAX = 64  # repr of a float has at most 24 characters


def procedure() -> dict:
    """Every setting of the ranking. It goes into the ranking's run id."""
    return {
        "revision": REVISION,
        "band_factor": BAND_FACTOR,
        "min_band_injections": MIN_BAND_INJECTIONS,
        "min_fraction": MIN_FRACTION,
        "interval": INTERVAL,
        "sigma": SIGMA,
    }


def _whole_rule() -> str:
    """The pass rule as the code compares it: '2 x matched >= injected' for MIN_FRACTION 0.5."""
    injected = "injected" if _PASS.numerator == 1 else f"{_PASS.numerator} x injected"
    return f"{_PASS.denominator} x matched >= {injected}"


# The exact labels of the three numbers a reader compares stars by.
LABELS = {
    "rate": "detections with measured ED >= min_ed per day of observing time in the sectors that passed",
    "test": f"matched injections with injected ED in [min_ed, {BAND_FACTOR:g} x min_ed)",
    "ed_ratio": "measured over injected ED of the matched injections whose measured ED is >= min_ed",
}

DECLARATION = {
    "flares": (
        "flare-mcp's own count, on the flares.csv of the detect_flares run of each star and sector: a flare is "
        "counted when AltaiPony's measured equivalent duration ed_rec, in seconds, is finite and at least min_ed "
        "(min_ed itself included). ed_rec is used as AltaiPony measured it, with no correction. A flare whose "
        "ed_rec is empty or not finite is never counted, and a warning says how many there were."
    ),
    "observing_time": (
        "flare-mcp's own: the observing time of a sector is the number of cadences left after cleaning in its "
        "detect_flares run (cadences_out of the last step that is not a diagnostic) times the cadence, in days "
        f"of {DAY_S:g} s. Gaps between cadences are not observing time. Stars are compared on the cadence counts "
        "themselves; the days are for reading."
    ),
    "test": (
        "flare-mcp's own: the usable injections of a sector are the scored injections of its "
        "estimate_completeness run whose injected equivalent duration ed_inj_s is finite and above zero. Those "
        f"with min_ed <= ed_inj_s < {BAND_FACTOR:g} x min_ed form the band, and one is matched when AltaiPony's "
        "match_flares recovered it (recovered is True). The sector passes when the band holds at least "
        f"{MIN_BAND_INJECTIONS} injections and at least {MIN_FRACTION:.0%} of them are matched, compared in "
        f'whole numbers as {_whole_rule()}. With fewer than {MIN_BAND_INJECTIONS} it is "{NOT_TESTED}", '
        f'otherwise "{UNDER}". The numbers shown are the {LABELS["test"]}.'
    ),
    "pooling": (
        "flare-mcp's own: one rate per star. The counted flares and the cadences of the sectors that pass are "
        "added up; sectors that do not pass are listed for the star and left out of its rate. A star without a "
        "passing sector is not ranked and is listed apart, with the flares and observing time of its sectors "
        "that have a detection."
    ),
    "rate": (
        f"rate_per_day = flares_above / observing_days over the sectors that passed: {LABELS['rate']}. It is not "
        "corrected for flares the search missed."
    ),
    "interval": (
        f'rate_low and rate_high are {POISSON_INTERVAL}(flares_above, interval="{INTERVAL}", sigma={SIGMA}) '
        "divided by observing_days: the central interval of a Poisson count at one standard deviation. It is "
        "the counting uncertainty of the flares in the sectors used, and nothing else."
    ),
    "order": (
        "flare-mcp's own: the highest rate first, compared exactly in whole numbers as N1 x C2 against N2 x C1 "
        "(N counted flares, C cadences of the sectors used), then by TIC id. Equal rates share a rank (1, 1, 3). "
        "overlaps_next is true when a star's interval reaches or overlaps that of the next ranked star, and "
        "false on the last one. Stars that are not ranked follow, by TIC id, and names that were not resolved "
        "come last."
    ),
    "ed_ratio": (
        "flare-mcp's own, reported only: ed_ratio_median is the median (the mean of the two middle values for "
        f"an even count) of the {LABELS['ed_ratio']}, det_ed_rec / ed_inj_s over the usable injections of any "
        "injected size, pooled over the sectors that passed. It shows how the measured ED of this star compares "
        "with the injected one, usually lower (a ratio under one) though a single ratio can be above one, and it "
        "is not applied to anything."
    ),
    "floors_tested": (
        "flare-mcp's own hint for choosing min_ed, per sector: the smallest and the largest injected size e (a "
        f"usable ed_inj_s) that, taken as the floor, has at least {MIN_BAND_INJECTIONS} usable injections in "
        f"[e, {BAND_FACTOR:g}e). A floor between the two can still be untested, and one slightly below the "
        "smaller can be tested."
    ),
}
# One line each for a reply; the full text is in provenance.json and result.json.
SHORT = {
    "flares": "flare-mcp's own count: AltaiPony ed_rec as measured, finite and >= min_ed",
    "observing_time": f"flare-mcp's own: cadences left after cleaning x cadence / {DAY_S:g} s",
    "test": (f"flare-mcp's own: >= {MIN_BAND_INJECTIONS} injected ED in [min_ed, {BAND_FACTOR:g} x min_ed), "
             f">= {MIN_FRACTION:.0%} matched"),
    "pooling": "flare-mcp's own: flares and cadences added over the sectors that pass",
    "rate": "flares_above / observing_days over the sectors that passed, not corrected for misses",
    "interval": f'astropy poisson_conf_interval("{INTERVAL}", sigma={SIGMA}) / observing_days',
    "order": "flare-mcp's own: highest rate first, exact N1 x C2 vs N2 x C1, then TIC id",
    "ed_ratio": "flare-mcp's own, reported only: median det_ed_rec / ed_inj_s of matches >= min_ed",
    "floors_tested": (f"flare-mcp's own hint: smallest and largest e with >= {MIN_BAND_INJECTIONS} injections "
                      f"in [e, {BAND_FACTOR:g}e)"),
}
CAVEAT = (
    "The rate is not corrected for missed flares. Measured ED is usually lower than injected ED, and the ratio "
    "differs from star to star, so the same min_ed is not the same true flare size on every star. The interval "
    "is the central counting uncertainty for the sectors used; stars whose intervals overlap are not separated. "
    f"Sectors that failed the {MIN_FRACTION:.0%} test are left out, so a star's recovery and rate describe its "
    "better sectors. Equivalent duration is relative to each star's own brightness and is not an energy. "
    "Recovery was measured away from detected flares."
)


def floor_text(min_ed: float) -> str:
    """min_ed as the summary, the reply and the plot print it: the shortest text that reads back
    as the same float (repr), with no ".0" on a whole number. Rounded, a floor of 8.000001 would
    read as 8 while a flare of exactly 8 s is not counted."""
    text = repr(float(min_ed))
    return text.removesuffix(".0")


def _check_cadence(cadence: object) -> int:
    if type(cadence) not in (int, float) or cadence not in CADENCES:
        raise ValueError(f"cadence must be 20 or 120 s, got {cadence!r}")
    return int(cadence)


def _check_min_ed(min_ed: object) -> float:
    if type(min_ed) not in (int, float) or not math.isfinite(min_ed) or min_ed <= 0:
        raise ValueError(f"min_ed must be a finite number of seconds above zero, got {min_ed!r}")
    return float(min_ed)


def _check_cadences(cadences: object) -> int:
    if type(cadences) is not int or cadences <= 0:
        raise ValueError(f"cadences must be a whole number above zero, got {cadences!r}")
    return cadences


def _number(value: object, column: str) -> float | None:
    """A cell as a finite float, or None when it is empty or not finite. Any other text, and a
    missing cell (None from a short row), is a damaged table and raises ValueError. Only the plain
    decimal spellings of _NUMBER_RE are read: float() also takes underscores ("1_0"), spaces and
    digits of other scripts, which no table writer here produces, and no cell is longer than
    NUMBER_CELL_MAX characters."""
    if value is None:
        raise ValueError(f"a {column} cell is missing")
    if value == "":
        return None
    if not isinstance(value, str) or len(value) > NUMBER_CELL_MAX or _NUMBER_RE.fullmatch(value) is None:
        raise ValueError(f"a {column} cell is not a number")
    number = float(value)
    return number if math.isfinite(number) else None


def _flag(value: object, column: str) -> bool:
    """The texts True and False; anything else is a damaged table and raises ValueError."""
    if value == "True":
        return True
    if value == "False":
        return False
    raise ValueError(f"a {column} cell is {value!r}, not True or False")


def observing_days(cadences: int, cadence: int) -> float:
    """DECLARATION["observing_time"]: ``cadences`` cadences of ``cadence`` seconds, in days."""
    return _check_cadences(cadences) * _check_cadence(cadence) / DAY_S


def _flare_counts(flare_rows: list[dict], min_ed: float) -> dict:
    eds = [_number(row["ed_rec"], "ed_rec") for row in flare_rows]
    return {
        "flares_total": len(eds),
        "flares_above": sum(1 for ed in eds if ed is not None and ed >= min_ed),
        "flares_without_ed": sum(1 for ed in eds if ed is None),
    }


def _status(band_injected: int, band_matched: int) -> str:
    """DECLARATION["test"], in whole numbers only."""
    if band_injected < MIN_BAND_INJECTIONS:
        return NOT_TESTED
    if band_matched * _PASS.denominator >= band_injected * _PASS.numerator:
        return PASSES
    return UNDER


def _floors_tested(sizes: list[float]) -> list[float] | None:
    """DECLARATION["floors_tested"]: [smallest, largest] tested floor among ``sizes``, or None."""
    ordered = sorted(sizes)
    tested = [e for e in ordered
              if bisect_left(ordered, BAND_FACTOR * e) - bisect_left(ordered, e) >= MIN_BAND_INJECTIONS]
    return [tested[0], tested[-1]] if tested else None


def sector_numbers(flare_rows: list[dict], injection_rows: list[dict], cadences: int, min_ed: float) -> dict:
    """The numbers of one measured star-sector, keys SECTOR_KEYS.

    ``flare_rows`` are the rows of the detection run's flares.csv, ``injection_rows`` those of the
    completeness run's injections.csv, ``cadences`` the cadences left after cleaning (above zero).
    ``ratios`` holds every ratio of DECLARATION["ed_ratio"] so the star can pool them."""
    min_ed = _check_min_ed(min_ed)
    cadences = _check_cadences(cadences)
    usable = []  # (ed_inj_s, matched, det_ed_rec or None)
    for row in injection_rows:
        if not _flag(row["scored"], "scored"):
            continue
        size = _number(row["ed_inj_s"], "ed_inj_s")
        if size is None or size <= 0:
            continue
        matched = _flag(row["recovered"], "recovered")
        usable.append((size, matched, _number(row["det_ed_rec"], "det_ed_rec") if matched else None))
    band = [matched for size, matched, _ in usable if min_ed <= size < BAND_FACTOR * min_ed]
    band_injected, band_matched = len(band), sum(band)
    return {
        "status": _status(band_injected, band_matched),
        **_flare_counts(flare_rows, min_ed),
        "cadences": cadences,
        "band_injected": band_injected,
        "band_matched": band_matched,
        "floors_tested_s": _floors_tested([size for size, _, _ in usable]),
        "ratios": [measured / size for size, matched, measured in usable
                   if matched and measured is not None and measured >= min_ed],
    }


def sector_cannot(reason: str, flare_rows: list[dict] | None = None, cadences: int | None = None,
                  min_ed: float | None = None) -> dict:
    """A star-sector that could not be measured, keys SECTOR_KEYS, with ``reason`` as its status.

    Without a detection, give the reason alone and every count is None. When the detection run
    finished (a later step failed), give its flare rows, its cadences and min_ed as well: the
    star's raw counts then include this sector, though it never passes."""
    if not isinstance(reason, str) or not reason or reason in MEASURED_STATUSES:
        raise ValueError(f"a sector that could not be measured needs a reason of its own, got {reason!r}")
    given = (flare_rows is not None, cadences is not None, min_ed is not None)
    if any(given) and not all(given):
        raise ValueError("flare_rows, cadences and min_ed go together")
    counts = dict.fromkeys(("flares_total", "flares_above", "flares_without_ed"))
    if all(given):
        counts = _flare_counts(flare_rows, _check_min_ed(min_ed))
        cadences = _check_cadences(cadences)
    return {
        "status": reason,
        **counts,
        "cadences": cadences,
        "band_injected": None,
        "band_matched": None,
        "floors_tested_s": None,
        "ratios": [],
    }


def _not_comparable(reason: str, sectors_total: int, flares_above: int | None, cadences: int | None,
                    days: float | None) -> dict:
    return {
        "comparable": False,
        "sectors_used": 0,
        "sectors_total": sectors_total,
        "flares_above": flares_above,
        "cadences": cadences,
        "observing_days": days,
        "rate_per_day": None,
        "rate_low": None,
        "rate_high": None,
        "band_injected": None,
        "band_matched": None,
        "ed_ratio_median": None,
        "reason": reason,
    }


def star_numbers(sector_records: dict, cadence: int) -> dict:
    """One star's numbers, keys STAR_KEYS, from ``sector_records``: {sector: record of
    sector_numbers or sector_cannot}, empty for a star without a sector at this cadence.

    With a passing sector the star is comparable (DECLARATION["pooling"], ["rate"], ["interval"],
    ["ed_ratio"]). Without one it is not, and ``reason`` is the first that holds of: a sector under
    the 50% test, a sector not tested at this size, the reason of the lowest sector, and
    NO_LIGHT_CURVE for a star without sectors. A star whose name was not resolved is
    star_not_resolved()."""
    cadence = _check_cadence(cadence)
    records = [sector_records[sector] for sector in sorted(sector_records)]
    passing = [r for r in records if r["status"] == PASSES]
    if not passing:
        detected = [r for r in records if r["flares_above"] is not None]
        flares = sum(r["flares_above"] for r in detected) if detected else None
        cadences = sum(r["cadences"] for r in detected) if detected else None
        statuses = [r["status"] for r in records]
        if UNDER in statuses:
            reason = UNDER
        elif NOT_TESTED in statuses:
            reason = NOT_TESTED
        else:
            reason = statuses[0] if statuses else NO_LIGHT_CURVE
        days = observing_days(cadences, cadence) if cadences else None
        return _not_comparable(reason, len(records), flares, cadences, days)

    from astropy.stats import poisson_conf_interval

    flares = sum(r["flares_above"] for r in passing)
    cadences = sum(r["cadences"] for r in passing)
    days = observing_days(cadences, cadence)
    low, high = poisson_conf_interval(flares, interval=INTERVAL, sigma=SIGMA)
    ratios = [ratio for r in passing for ratio in r["ratios"]]
    return {
        "comparable": True,
        "sectors_used": len(passing),
        "sectors_total": len(records),
        "flares_above": flares,
        "cadences": cadences,
        "observing_days": days,
        "rate_per_day": flares / days,
        "rate_low": float(low) / days,
        "rate_high": float(high) / days,
        "band_injected": sum(r["band_injected"] for r in passing),
        "band_matched": sum(r["band_matched"] for r in passing),
        "ed_ratio_median": float(statistics.median(ratios)) if ratios else None,
        "reason": None,
    }


def star_not_resolved() -> dict:
    """The numbers of a target whose name was not resolved to a TIC id, keys STAR_KEYS."""
    return _not_comparable(NOT_RESOLVED, 0, None, None, None)


def _faster(a: dict, b: dict) -> int:
    """-1 when ``a`` comes before ``b``: the higher rate in whole numbers, then the lower TIC id."""
    left, right = a["flares_above"] * b["cadences"], b["flares_above"] * a["cadences"]
    if left != right:
        return -1 if left > right else 1
    return (a["tic_id"] > b["tic_id"]) - (a["tic_id"] < b["tic_id"])


def _same_rate(a: dict, b: dict) -> bool:
    return a["flares_above"] * b["cadences"] == b["flares_above"] * a["cadences"]


def order(stars: list[dict]) -> list[dict]:
    """DECLARATION["order"]: new dicts with ``rank`` and ``overlaps_next`` added, ranked stars first.

    Each star is a dict of star_numbers' keys plus ``tic_id`` (an int, or None for a name that was
    not resolved); other keys are kept. All stars of one ranking share one cadence, so comparing
    cadence counts compares observing times. A star that is not comparable has both new keys None."""
    ranked = [s for s in stars if s["comparable"]]
    if any(type(s["tic_id"]) is not int for s in ranked):
        raise ValueError("a ranked star needs a TIC id")
    ranked.sort(key=cmp_to_key(_faster))
    out: list[dict] = []
    for i, star in enumerate(ranked):
        rank = out[-1]["rank"] if i and _same_rate(star, ranked[i - 1]) else i + 1
        after = ranked[i + 1] if i + 1 < len(ranked) else None
        overlaps = (after is not None and star["rate_low"] <= after["rate_high"]
                    and after["rate_low"] <= star["rate_high"])
        out.append({**star, "rank": rank, "overlaps_next": overlaps})
    rest = [s for s in stars if not s["comparable"]]
    # sorted() keeps the given order of equal keys, so the unresolved names stay in theirs.
    rest = sorted(rest, key=lambda s: (s["tic_id"] is None, s["tic_id"] or 0))
    return out + [{**star, "rank": None, "overlaps_next": None} for star in rest]
