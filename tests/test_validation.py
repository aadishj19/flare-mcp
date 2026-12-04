import pytest

from flare_mcp import validation as v
from flare_mcp.validation import InvalidInput

NBSP = chr(0xA0)  # no-break space
EN_DASH = chr(0x2013)
CURLY_APOSTROPHE = chr(0x2019)


@pytest.mark.parametrize(
    ("given", "expected"),
    [
        ("TIC 441420236", 441420236),
        ("tic441420236", 441420236),
        ("  TIC   441420236 ", 441420236),
        ("TIC 10005000540", 10005000540),  # 11 digits, a real TIC 8 id (NGC 104 at MAST)
        ("AU Mic", "AU Mic"),
        ("  AU   Mic ", "AU Mic"),
        # Python counts a no-break space as whitespace, so it is collapsed like any other.
        ("AU" + NBSP + "Mic", "AU Mic"),
        ("BD+20 1790", "BD+20 1790"),
        ("TOI-700", "TOI-700"),
        ("Gl 65.A", "Gl 65.A"),
        ("Barnard's Star", "Barnard's Star"),
    ],
)
def test_target_accepted(given, expected):
    assert v.validate_target(given) == expected


@pytest.mark.parametrize(
    "bad",
    [
        "",
        "   ",
        "TIC 0",
        "TIC 123456789012",
        "../etc/passwd",
        "AU Mic; rm -rf ~",
        "star/name",
        "$(whoami)",
        "a" * 41,
        "+-.",
        "AU Mic" + EN_DASH + "b",
        "Barnard" + CURLY_APOSTROPHE + "s Star",
        'Barnard"s Star',
        "V* AU Mic",
        123,
        None,
        True,
    ],
)
def test_target_rejected(bad):
    with pytest.raises(InvalidInput):
        v.validate_target(bad)


@pytest.mark.parametrize("huge", ["TIC " + "1" * 200000, "A" * 200000, " " * 101 + "AU Mic"])
def test_long_input_is_refused_before_any_pattern_and_not_echoed(huge):
    with pytest.raises(InvalidInput) as caught:
        v.validate_target(huge)
    assert "longer than 100 characters" in str(caught.value)
    assert len(str(caught.value)) < 100


def test_error_messages_echo_at_most_60_characters_of_input():
    for call, value in [
        (v.validate_target, "x/" * 45),
        (v.validate_target, "TIC " + "9" * 90),
        (v.validate_run_id, "a" * 5000),
        (v.validate_sector, 10**5000),
        (v.validate_mission, "K" * 5000),
    ]:
        with pytest.raises(InvalidInput) as caught:
            call(value)
        assert len(str(caught.value)) < 200
    assert len(v.short_repr("z" * 1000)) == v.ECHO_LENGTH


@pytest.mark.parametrize(
    "near_miss",
    ["TIC-441420236", "TIC 441420236.", "TIC +5", "TIC 5.0", "TIC", "TICTIC 5", "tic 5 b", "Tic Toc"],
)
def test_near_miss_tic_ids_are_refused_not_sent_as_names(near_miss):
    with pytest.raises(InvalidInput, match="Write it as 'TIC 441420236'"):
        v.validate_target(near_miss)


def test_dotless_i_does_not_make_a_tic_id():
    # Without re.ASCII, IGNORECASE lets the dotless i (U+0131) match "I".
    with pytest.raises(InvalidInput):
        v.validate_target("T" + chr(0x131) + "C 5")


def test_short_repr_survives_any_repr_failure():
    deep: list = []
    for _ in range(100000):
        deep = [deep]
    assert v.short_repr(deep) == "a list that cannot be shown"

    class Broken:
        def __repr__(self):
            raise KeyError("boom")

    assert v.short_repr(Broken()) == "a Broken that cannot be shown"
    with pytest.raises(InvalidInput, match="cannot be shown"):
        v.validate_mission(deep)


def test_rejection_message_lists_the_apostrophe():
    with pytest.raises(InvalidInput, match="letters, digits, spaces and \\+ - \\. '"):
        v.validate_target("V* AU Mic")


def test_sector():
    assert v.validate_sector(27) == 27
    for bad in (0, -1, 1000, True, False, 27.0, "27", None):
        with pytest.raises(InvalidInput):
            v.validate_sector(bad)


def test_cadence():
    assert v.validate_cadence(20) == 20
    assert v.validate_cadence(120) == 120
    for bad in (60, 200, 1800, 0, True, 20.0, "20"):
        with pytest.raises(InvalidInput):
            v.validate_cadence(bad)


def test_mission_and_method():
    assert v.validate_mission("TESS") == "TESS"
    assert v.validate_method("altaipony") == "altaipony"
    for bad in ("Kepler", "K2", "tess", "", None):
        with pytest.raises(InvalidInput):
            v.validate_mission(bad)
    for bad in ("stella", "AltaiPony", "", None):
        with pytest.raises(InvalidInput):
            v.validate_method(bad)


def test_thresholds():
    assert v.validate_threshold(None, "n1") is None
    assert [v.validate_threshold(x, "n1") for x in (2, 10)] == [2, 10]
    assert [v.validate_threshold(x, "n2") for x in (1, 10)] == [1, 10]
    assert [v.validate_threshold(x, "n3") for x in (2, 30)] == [2, 30]
    for name, bad in [("n1", 1), ("n1", 11), ("n2", 0), ("n3", 1), ("n3", 31), ("n1", 3.0), ("n2", True), ("n3", "3")]:
        with pytest.raises(InvalidInput, match=name):
            v.validate_threshold(bad, name)
    with pytest.raises(InvalidInput) as caught:
        v.validate_threshold(10**5000, "n3")
    assert len(str(caught.value)) < 200


def test_rounds():
    assert v.validate_rounds(None, 100) is None
    assert [v.validate_rounds(x, 100) for x in (1, 48, 100)] == [1, 48, 100]
    for bad in (0, -1, 101):
        with pytest.raises(InvalidInput, match="rounds must be between 1 and 100"):
            v.validate_rounds(bad, 100)
    for bad in (True, False, 2.0, "2", [2]):
        with pytest.raises(InvalidInput, match="rounds must be an integer"):
            v.validate_rounds(bad, 100)
    with pytest.raises(InvalidInput) as caught:
        v.validate_rounds(10**5000, 100)
    assert len(str(caught.value)) < 200


def test_qpp_flares():
    assert [v.validate_qpp_flares(x, 5) for x in (0, 1, 5)] == [0, 1, 5]
    assert v.validate_qpp_flares(0, 0) == 0
    for bad, maximum in ((-1, 5), (6, 5), (1, 0)):
        with pytest.raises(InvalidInput, match=f"qpp_flares must be between 0 and {maximum}"):
            v.validate_qpp_flares(bad, maximum)
    for bad in (None, True, False, 2.0, "2", [2]):
        with pytest.raises(InvalidInput, match="qpp_flares must be an integer"):
            v.validate_qpp_flares(bad, 5)
    with pytest.raises(InvalidInput) as caught:
        v.validate_qpp_flares(10**5000, 5)
    assert len(str(caught.value)) < 200


def test_targets():
    assert v.validate_targets(["tic 05", " AU   Mic ", "TIC 441420236"], 20) == ["TIC 5", "AU Mic", "TIC 441420236"]
    for stored in v.validate_targets(["tic 05", "AU  Mic"], 20):
        assert v.stored_target(v.validate_target(stored)) == stored  # a stored target passes again
    assert v.validate_targets(["TIC 1"], 1) == ["TIC 1"]
    for bad, says in (
        ([], "1 to 20 stars, got 0"),
        ([f"TIC {i}" for i in range(1, 22)], "1 to 20 stars, got 21"),
        ("TIC 5", "must be a list"),
        (("TIC 5",), "must be a list"),
        (["TIC 05", "tic5"], "'TIC 5' twice"),
        (["AU Mic", "AU  Mic"], "'AU Mic' twice"),
        (["TIC 5", 5], "must be text"),
        (["TIC 0"], "not a valid TIC id"),
    ):
        with pytest.raises(InvalidInput, match=says):
            v.validate_targets(bad, 20)


def test_min_ed():
    assert [v.validate_min_ed(x) for x in (0.001, 5, 8.5, 1_000_000)] == [0.001, 5.0, 8.5, 1_000_000.0]
    assert type(v.validate_min_ed(5)) is float
    for bad in (0, 0.0009, -1.0, 1_000_000.5, float("nan"), float("inf"), -float("inf"), 10**400):
        with pytest.raises(InvalidInput, match="min_ed must be between 0.001 and 1e\\+06 seconds"):
            v.validate_min_ed(bad)
    for bad in (True, False, "5", None, [5]):
        with pytest.raises(InvalidInput, match="min_ed must be a number of seconds"):
            v.validate_min_ed(bad)
    with pytest.raises(InvalidInput) as caught:
        v.validate_min_ed(10**5000)
    assert len(str(caught.value)) < 200


def test_sectors():
    assert v.validate_sectors(None, 60) is None
    assert v.validate_sectors([12, 1, 11], 60) == [1, 11, 12]
    for bad, says in (
        ([], "1 to 60 sectors, got 0"),
        (list(range(1, 62)), "1 to 60 sectors, got 61"),
        ((11,), "must be a list"),
        ("11", "must be a list"),
        ([11, 11], "twice"),
        ([0], "sector"),
        ([True], "sector"),
        ([11.0], "sector"),
    ):
        with pytest.raises(InvalidInput, match=says):
            v.validate_sectors(bad, 60)


@pytest.mark.parametrize(
    ("check", "pasted"),
    [
        (v.validate_job_id, "/home/someuser/.flare-mcp/jobs/0123456789abcdef"),
        (v.validate_run_id, "C:\\Users\\someuser\\run"),
        (v.validate_target, "~someuser/star"),
        (v.validate_target, "TIC/someuser"),
        (v.validate_method, "/home/someuser/altaipony"),
    ],
)
def test_path_like_input_is_never_echoed(check, pasted):
    with pytest.raises(InvalidInput) as caught:
        check(pasted)
    message = str(caught.value)
    assert "someuser" not in message
    assert "looks like a file path and is not shown" in message


@pytest.mark.parametrize("check", [v.validate_run_id, v.validate_job_id])
def test_ids(check):
    good = "0123456789abcdef"
    assert check(good) == good
    for bad in (
        "../0123456789abc",
        "0123456789abcde/",
        "/tmp/0123456789a",
        "0123456789ABCDEF",
        "0123456789abcde",
        "0123456789abcdef0",
        "0123456789abcdef\n",
        " 0123456789abcdef",
        "..",
        "",
        0x0123456789ABCDEF,
        None,
        True,
    ):
        with pytest.raises(InvalidInput):
            check(bad)
