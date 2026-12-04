"""The parts of survey_flares that are flare-mcp's own and not a library call.

The flares and their equivalent durations come from AltaiPony's search in the detect_flares run of
each star and sector, and the QPP verdicts from the test_qpp procedure (qpp_procedure.py). The
observing time, the flares per day, the count of short detections, the choice of the flares that
get a QPP test and the count of QPP candidates are flare-mcp's own, and this module holds them.
DECLARATION states each of them in full, and carries over word for word the caveats of
detect_flares and test_qpp that hold for every row of a survey; it is copied into every
result.json and provenance.json. procedure() holds every setting and goes into the survey's run
id, so a change of any of them gives a new survey.

Nothing here reads a file. The caveats of the two tools are taken from their own modules rather
than copied, so they cannot drift apart. Rows arrive as csv.DictReader gives them from flares.csv:
every value is text, and an undefined cell is an empty string.
"""

from flare_mcp import qpp_procedure, rank_procedure
from flare_mcp.tasks import flares, observations, qpp, rank

REVISION = 1
# A detection of this many cadences or fewer is the one detect_flares warns about.
SHORT_CADENCES = flares.SHORT_CADENCES
QPP_SELECTION = "the largest finite ed_rec first, of equal ones the earlier row"

# The columns the survey reads from a detection's flares.csv; the task checks that the table has
# every one, so a table without one is a mismatch and never a KeyError.
FLARE_COLUMNS_READ = ("ed_rec", "ampl_rec", "derived_n_cadences", "tstart", "tstop")

# ---- the status of a row ----

# A star-sector whose detection finished with cadences left. Every other status is the reason it
# was not measured: the ranking's reasons (tasks/survey.py takes them from rank.py) and these.
MEASURED = "measured"
# The star search lists no SPOC light curve at this cadence in this sector (or none at all at it).
NO_LIGHT_CURVE = rank_procedure.NO_LIGHT_CURVE
# The detection's own product search found none, although the star search may have listed one.
NO_PRODUCT = "no SPOC light curve found at this cadence"
# A target name that did not lead to one TIC star, and a star the archive lists no light curve for.
NOT_RESOLVED = rank_procedure.NOT_RESOLVED
NOT_LISTED = "no light curve listed"

# ---- the files of a survey ----

# survey.csv, one row per star-sector.
SURVEY_COLUMNS = (
    "target", "tic_id", "sector", "status", "flares", "short_detections", "observing_days", "flares_per_day",
    "largest_ed_s", "largest_amplitude", "qpp_tested", "qpp_candidates", "detection_run_id", "data_checksum",
    "flares_sha256", "made_at",
)
# survey_stars.csv, one row per target that is not merged into an earlier one.
STAR_COLUMNS = (
    "target", "also_given_as", "tic_id", "status", "sectors_measured", "sectors_not_measured", "flares",
    "observing_days", "flares_per_day", "qpp_tested", "qpp_candidates",
)
# survey_qpp.csv, one row per tested flare, written only when qpp_flares is above 0.
QPP_COLUMNS = (
    "tic_id", "sector", "flare", "tstart", "tstop", "ed_rec", "verdict", "period_s", "period_width_s",
    "low_fit_probability", "fits_failed", "qpp_run_id", "flares_sha256",
)
# The star rows the reply shows (never also_given_as, which can be long).
REPLY_STAR_COLUMNS = (
    "target", "tic_id", "status", "sectors_measured", "flares", "observing_days", "flares_per_day", "qpp_candidates",
)
# The QPP candidates the reply shows: rows of survey_qpp.csv whose verdict is CANDIDATE, so the
# verdict itself is left out.
REPLY_QPP_COLUMNS = ("tic_id", "sector", "flare", "period_s", "period_width_s", "low_fit_probability", "qpp_run_id")
# The verdict of a flare chosen for a QPP test whose light-curve file lightkurve could not read for
# it: the ranking's text for an unreadable file. It is not a test_qpp verdict, and such a flare is
# not counted in qpp_tested.
QPP_UNREADABLE = rank.UNREADABLE


def procedure() -> dict:
    """Every setting of the survey. It goes into the survey's run id."""
    return {
        "revision": REVISION,
        "day_s": rank_procedure.DAY_S,
        "short_cadences": SHORT_CADENCES,
        "qpp_selection": QPP_SELECTION,
    }


DECLARATION = {
    "observing_time": (
        "flare-mcp's own, counted as rank_flare_rates counts it: the observing time of a sector is the number of "
        "cadences left after cleaning in its detect_flares run (cadences_out of the last step that is not a "
        f"diagnostic) times the cadence, in days of {rank_procedure.DAY_S:g} s. Gaps between cadences are not "
        "observing time."
    ),
    "flares_per_day": (
        "flare-mcp's own: flares_per_day = flares / observing_days, for one sector, and for a star over its "
        "measured sectors together (their flares and cadences added up). It is a raw count per day. It is not "
        "corrected for flares the search missed, and the share of flares the search finds differs from star to "
        "star and from sector to sector, so it must not be compared between stars. rank_flare_rates compares "
        "stars, above an equivalent duration where every sector is shown to recover flares."
    ),
    "short_detections": (
        f"flare-mcp's own: short_detections counts the flares of {SHORT_CADENCES} cadences or fewer "
        "(derived_n_cadences in flares.csv), the detections detect_flares warns about. A cosmic ray is an upward "
        "spike of one or two cadences, so such a detection can be a cosmic ray or noise and not a flare. flares "
        "and flares_per_day include them."
    ),
    "qpp_selection": (
        "flare-mcp's own rule: in each measured star-sector the qpp_flares flares with the largest equivalent "
        "duration (AltaiPony's ed_rec, finite values only) are tested with test_qpp, of equal ones the earlier row "
        "of flares.csv first. The rule favours long, large flares, and those are the flares whose equivalent "
        "duration the detrending underestimates most (see long_flares)."
    ),
    "qpp_candidates": (
        f'flare-mcp\'s own count: qpp_candidates counts the tested flares whose verdict is "{qpp_procedure.CANDIDATE}" '
        "and no other verdict. A period listed with another verdict is not a detection. qpp_candidates divided by "
        "qpp_tested is not an occurrence rate of QPPs, because the false-alarm rate of the procedure was not "
        "measured."
    ),
    "qpp_columns": (
        "survey_qpp.csv gives test_qpp's own verdict, period and width for each tested flare, empty where test_qpp "
        "reports none. low_fit_probability is test_qpp's flag for a reported window whose bump model has an AFINO "
        f"fit probability below {qpp_procedure.FIT_PROBABILITY_FLOOR:g} for a seed. fits_failed counts the fits "
        "test_qpp records as failed, which count as not passing. A flare whose light-curve file could not be read "
        f"has the verdict {QPP_UNREADABLE} and is not counted in qpp_tested."
    ),
    "names": (
        "A star name is matched to a TIC id by position only: MAST turns the name into sky coordinates, and the "
        f"one catalog star within {observations.MATCH_RADIUS_ARCSEC:g} arcsec of them is taken, which for a "
        "cluster or a multiple system can be an arbitrary member. Targets that give the same TIC id are counted "
        "once, under the first of them."
    ),
    "dated_record": (
        "Each row was true when it was made (made_at), for the detection run, data checksum and flare table it "
        "names. A run made again later, for example after the archive re-released a file, can differ. The survey "
        "does not check every stored run again on each call."
    ),
    "neighbors": flares.NEIGHBOR_WARNING,
    "long_flares": flares.LONG_FLARE_WARNING,
    "qpp_neighbors": qpp.NEIGHBOR_WARNING,
    "qpp_caveat": qpp_procedure.CAVEAT,
}
# What a reply carries of DECLARATION: the sentences a reader must not miss, each short. DECLARATION
# is about 4000 characters as JSON, too long for a reply of under 6000 characters with its rows, so a
# reply names provenance.json for the full text. The QPP entries are left out of the reply of a
# survey without QPP tests (short_declaration).
SHORT_DECLARATION = {
    "flares_per_day": (
        "flare-mcp's own: flares / observing_days, not corrected for missed flares and not comparable between "
        "stars; rank_flare_rates compares stars"
    ),
    "short_detections": (
        f"flares and flares_per_day include detections of {SHORT_CADENCES} cadences or fewer, which can be cosmic "
        "rays or noise"
    ),
    "qpp_selection": (
        f"flare-mcp's own: qpp_flares flares of each star-sector are tested, {QPP_SELECTION}; this favours long "
        "flares, whose ED is the most underestimated"
    ),
    "qpp_candidates": (
        f'flare-mcp\'s own count of the verdict "{qpp_procedure.CANDIDATE}" only; over qpp_tested it is not an '
        "occurrence rate, as the false-alarm rate was not measured"
    ),
    "dated_record": "each row was true when it was made (made_at); a run made again later can differ",
    "full_text": "the full declaration, with the caveats of detect_flares and test_qpp, is in provenance.json",
}
SHORT_QPP_KEYS = ("qpp_selection", "qpp_candidates")
# The most characters SHORT_DECLARATION may have as JSON, so that a reply keeps room for its rows.
SHORT_DECLARATION_MAX = 1000


def short_declaration(qpp_tested: bool) -> dict:
    """SHORT_DECLARATION for a reply: without the QPP entries when the survey tested no flare."""
    return {key: text for key, text in SHORT_DECLARATION.items() if qpp_tested or key not in SHORT_QPP_KEYS}


CAVEAT = (
    "These are raw detection counts. They are not corrected for missed flares and must not be compared between "
    "stars; rank_flare_rates compares stars. flares and flares_per_day include detections of "
    f"{SHORT_CADENCES} cadences or fewer, which can be noise. Equivalent duration is relative to each star's own "
    "brightness and is not an energy."
)


def _cadence_count(value: object) -> int:
    """A derived_n_cadences cell: a whole number from 1, as flares.csv writes it. Anything else is a
    damaged table and raises ValueError."""
    number = rank_procedure._number(value, "derived_n_cadences")
    if number is None or not number.is_integer() or number < 1:
        raise ValueError("a derived_n_cadences cell is not a whole number from 1")
    return int(number)


def sector_numbers(rows: list[dict]) -> dict:
    """The numbers of one measured star-sector from the rows of its flares.csv: the flares, the
    short detections (derived_n_cadences <= SHORT_CADENCES, DECLARATION["short_detections"]), and
    the largest finite ed_rec and ampl_rec of its flares (None when no flare has one). A damaged
    cell raises ValueError."""
    eds = [rank_procedure._number(row["ed_rec"], "ed_rec") for row in rows]
    amplitudes = [rank_procedure._number(row["ampl_rec"], "ampl_rec") for row in rows]
    lengths = [_cadence_count(row["derived_n_cadences"]) for row in rows]
    eds = [ed for ed in eds if ed is not None]
    amplitudes = [a for a in amplitudes if a is not None]
    return {
        "flares": len(rows),
        "short_detections": sum(1 for n in lengths if n <= SHORT_CADENCES),
        "largest_ed_s": max(eds) if eds else None,
        "largest_amplitude": max(amplitudes) if amplitudes else None,
    }


def largest(rows: list[dict], n: int) -> list[int]:
    """DECLARATION["qpp_selection"]: the flare numbers (1-based rows of flares.csv) of the ``n``
    flares with the largest finite ed_rec, the largest first and of equal ones the earlier row
    first. A flare whose ed_rec is empty or not finite is never chosen, so fewer than ``n`` can
    come back. A damaged cell raises ValueError, as in rank_procedure."""
    if type(n) is not int or n < 0:
        raise ValueError(f"n must be a whole number from 0, got {n!r}")
    sized = []
    for number, row in enumerate(rows, start=1):
        ed = rank_procedure._number(row["ed_rec"], "ed_rec")
        if ed is not None:
            sized.append((-ed, number))
    return [number for _, number in sorted(sized)[:n]]
