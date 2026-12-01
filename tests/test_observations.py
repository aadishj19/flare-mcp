import json
import os
from datetime import datetime, timedelta, timezone

import pytest

from flare_mcp.tasks import observations
from flare_mcp.validation import InvalidInput

TIC = 441420236
NEIGHBOUR = 441420237


def row(sector, cadence, author, product, target=TIC, year=2020):
    return {
        "target_name": str(target),
        "sector": sector,
        "cadence_s": cadence,
        "author": author,
        "year": year,
        "product": product,
    }


FAKE_ROWS = [
    row(27, 20, "SPOC", "tess2020-s0027-a_fast-lc.fits"),
    row(27, 120, "SPOC", "tess2020-s0027-s_lc.fits"),
    row(27, 600, "TESS-SPOC", "hlsp_tess-spoc_s0027_lc.fits"),
    row(27, 200, "QLP", "hlsp_qlp_tess_ffi_s0027_llc.fits"),
    row(1, 120, "TASOC", "hlsp_tasoc_tess_tpf_s0001_lc.fits", year=2018),
    row(1, 120, "SPOC", "tess2018-s0001-s_lc.fits", year=2018),
    row(27, 20, "SPOC", "neighbour-a_fast-lc.fits", target=NEIGHBOUR),
]


@pytest.fixture
def fake_mast(monkeypatch):
    """Replace both network calls. Returns a dict counting the calls."""
    calls = {"resolve": 0, "search": 0, "rows": FAKE_ROWS}

    def resolve(name):
        calls["resolve"] += 1
        if name == "AU Mic":
            return TIC
        raise observations.NameNotResolved(f"The name {name!r} does not match exactly one star")

    def search(tic_id):
        calls["search"] += 1
        return [dict(r) for r in calls["rows"]]

    monkeypatch.setattr(observations, "resolve_tic", resolve)
    monkeypatch.setattr(observations, "search_mast", search)
    return calls


def cache_file(home, tic=TIC):
    return home / "mast" / "searches" / f"tic{tic}.json"


# ---- find_observations with both network calls faked ----


def test_rows_filtered_classified_and_sorted(fake_mast):
    result = observations.find_observations("AU Mic")
    rows = result["observations"]
    assert all("neighbour" not in r["product"] for r in rows)
    assert len(rows) == 6
    assert [(r["sector"], r["cadence_s"], r["author"]) for r in rows if r["analysable"]] == [
        (1, 120, "SPOC"),
        (27, 20, "SPOC"),
        (27, 120, "SPOC"),
    ]
    reasons = {r["author"]: r["reason"] for r in rows if not r["analysable"]}
    assert reasons["TESS-SPOC"] == "full-frame-image light curve from TESS-SPOC"
    assert reasons["QLP"] == "full-frame-image light curve from QLP"
    assert reasons["TASOC"] == "TASOC light curve, not SPOC"
    assert set(result) == {"summary", "observations", "files", "provenance", "warnings"}
    assert result["files"] == []
    prov = result["provenance"]
    assert (prov["target"], prov["tic_id"], prov["mission"], prov["from_cache"]) == ("AU Mic", TIC, "TESS", False)
    assert result["summary"] == (
        "TIC 441420236: 6 TESS light curves in 2 sectors, 3 of them can be analysed (SPOC 20 s or 120 s)."
        " Sectors with an analysable light curve: 1, 27."
    )
    [warning] = result["warnings"]
    assert "matched by position only" in warning
    assert "TIC 441420236" in warning
    assert "cluster or a multiple system" in warning
    json.dumps(result)


def test_tic_target_skips_name_resolution(fake_mast):
    result = observations.find_observations("tic441420236")
    assert fake_mast["resolve"] == 0
    assert result["provenance"]["tic_id"] == TIC
    assert result["provenance"]["target"] == "TIC 441420236"
    assert result["warnings"] == []


def test_provenance_target_is_the_cleaned_name(fake_mast):
    result = observations.find_observations(" AU\t\n Mic\r")
    assert result["provenance"]["target"] == "AU Mic"


# ---- classification ----


@pytest.mark.parametrize(
    ("author", "cadence", "product", "analysable", "reason"),
    [
        ("SPOC", 20, "a_fast-lc.fits", True, "SPOC 20 s light curve"),
        ("SPOC", 120, "s_lc.fits", True, "SPOC 120 s light curve"),
        ("SPOC", 1800, "s_lc.fits", False, "SPOC at 1800 s cadence, only 20 s and 120 s are supported"),
        ("SPOC", 200, "s_lc.fits", False, "SPOC at 200 s cadence, only 20 s and 120 s are supported"),
        ("TARS", 1800, "hlsp_tars_tess_ffi_s0001_lc.fits", False, "full-frame-image light curve from TARS"),
        ("TASOC", 120, "hlsp_tasoc_tess_tpf_s0001.fits", False, "TASOC light curve, not SPOC"),
    ],
)
def test_classify(author, cadence, product, analysable, reason):
    assert observations._classify(row(1, cadence, author, product)) == (analysable, reason)


# ---- the cache ----


def test_cache_hit_then_expiry(fake_mast, isolated_home):
    first = observations.find_observations("TIC 441420236")
    path = cache_file(isolated_home)
    assert path.exists()
    assert list(path.parent.glob("*.tmp")) == []

    second = observations.find_observations("AU Mic")
    assert fake_mast["search"] == 1
    assert second["provenance"]["from_cache"] is True
    assert second["provenance"]["searched_at"] == first["provenance"]["searched_at"]
    assert second["observations"] == first["observations"]

    cached = json.loads(path.read_text())
    cached["searched_at"] = (datetime.now(timezone.utc) - timedelta(days=8)).isoformat()
    path.write_text(json.dumps(cached))
    third = observations.find_observations("TIC 441420236")
    assert fake_mast["search"] == 2
    assert third["provenance"]["from_cache"] is False


def test_future_dated_cache_is_ignored(fake_mast, isolated_home):
    observations.find_observations("TIC 441420236")
    path = cache_file(isolated_home)
    cached = json.loads(path.read_text())
    cached["searched_at"] = (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat()
    path.write_text(json.dumps(cached))
    assert observations.find_observations("TIC 441420236")["provenance"]["from_cache"] is False


def test_cache_days_zero_writes_nothing(fake_mast, isolated_home, monkeypatch):
    monkeypatch.setenv("FLARE_MCP_SEARCH_CACHE_DAYS", "0")
    observations.find_observations("TIC 441420236")
    observations.find_observations("TIC 441420236")
    assert fake_mast["search"] == 2
    assert not cache_file(isolated_home).exists()


def good_cache():
    return {
        "tic_id": TIC,
        "searched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "lightkurve_version": "2.6.0",
        "skipped_rows": 0,
        "rows": [{"sector": 27, "cadence_s": 20, "author": "SPOC", "year": 2020, "product": "a.fits"}],
    }


def test_a_well_formed_cache_is_served(fake_mast, isolated_home):
    path = cache_file(isolated_home)
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(good_cache()))
    result = observations.find_observations("TIC 441420236")
    assert result["provenance"]["from_cache"] is True
    assert fake_mast["search"] == 0


def _with(**changes):
    data = good_cache()
    data.update(changes)
    return json.dumps(data)


def _row_with(**changes):
    data = good_cache()
    data["rows"][0].update(changes)
    return json.dumps(data)


BROKEN_CACHES = {
    "not json": "{not json",
    "deeply nested": "[" * 200000,
    "a list": "[]",
    "rows empty dict": _with(rows=[{}]),
    "rows a number": _with(rows=[1]),
    "rows not a list": _with(rows={"a": 1}),
    "sector text": _row_with(sector="x"),
    "sector bool": _row_with(sector=True),
    "year float": _row_with(year=2020.0),
    "author number": _row_with(author=5),
    "extra key": _row_with(extra=1),
    "missing key": json.dumps({**good_cache(), "rows": [{"sector": 27}]}),
    "other star": _with(tic_id=5),
    "tic id text": _with(tic_id=str(TIC)),
    "version number": _with(lightkurve_version=2.6),
    "no skipped count": json.dumps({k: v for k, v in good_cache().items() if k != "skipped_rows"}),
    "naive time": _with(searched_at=datetime.now().isoformat()),
    "time number": _with(searched_at=5),
    # A JSON escape for a lone surrogate parses, but cannot be sent to the client as UTF-8.
    "surrogate author": _row_with(author="X").replace('"X"', '"\\udcff"'),
    "surrogate product": _row_with(product="X").replace('"X"', '"\\udcff"'),
    "surrogate version": _with(lightkurve_version="X").replace('"X"', '"\\udcff"'),
    "surrogate time": _with(searched_at="X").replace('"X"', '"\\udcff"'),
    "sector zero": _row_with(sector=0),
    "sector huge": _row_with(sector=10**4000 - 1),
    "cadence negative": _row_with(cadence_s=-20),
    "year zero": _row_with(year=0),
    "skipped negative": _with(skipped_rows=-1),
    "skipped huge": _with(skipped_rows=10**4000 - 1),
    "rows empty": _with(rows=[]),
}


@pytest.mark.parametrize("content", BROKEN_CACHES.values(), ids=BROKEN_CACHES.keys())
def test_a_wrong_shaped_cache_is_a_miss(fake_mast, isolated_home, content):
    path = cache_file(isolated_home)
    path.parent.mkdir(parents=True)
    path.write_text(content)
    result = observations.find_observations("TIC 441420236")
    assert result["provenance"]["from_cache"] is False
    assert fake_mast["search"] == 1


def test_another_stars_file_is_not_served(fake_mast, isolated_home):
    data = good_cache()
    data["tic_id"] = TIC
    path = cache_file(isolated_home, tic=5)
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(data))
    assert observations.find_observations("TIC 5")["provenance"]["from_cache"] is False


@pytest.mark.parametrize("breakage", ["home is a file", "cache path is a folder", "home not writable"])
def test_a_failed_cache_write_keeps_the_result(fake_mast, isolated_home, breakage):
    if breakage == "home is a file":
        isolated_home.write_text("")
    elif breakage == "cache path is a folder":
        cache_file(isolated_home).mkdir(parents=True)
    else:
        if os.geteuid() == 0:
            pytest.skip("root can write anywhere")
        isolated_home.mkdir()
        isolated_home.chmod(0o500)
    try:
        result = observations.find_observations("TIC 441420236")
    finally:
        if isolated_home.is_dir():
            isolated_home.chmod(0o700)
    assert len(result["observations"]) == 6
    assert "could not be saved in the local cache" in result["warnings"][-1]
    assert str(isolated_home) not in " ".join(result["warnings"])


def test_write_atomic_leaves_no_partial_file(isolated_home, monkeypatch):
    path = isolated_home / "x" / "out.json"

    def dump_then_fail(data, handle, **kwargs):
        handle.write('{"half": ')
        raise ValueError("disk full")

    monkeypatch.setattr(observations.json, "dump", dump_then_fail)
    with pytest.raises(ValueError):
        observations._write_atomic(path, {"a": 1})
    assert not path.exists()
    assert list(path.parent.iterdir()) == []


# ---- other results and errors ----


def test_skipped_rows_are_reported(fake_mast):
    fake_mast["rows"] = FAKE_ROWS + [row(None, 120, "SPOC", "a.fits"), row(5, 120, "SPOC", "b.fits", year=None)]
    result = observations.find_observations("TIC 441420236")
    assert "Left out 2 rows of the archive answer" in result["warnings"][-1]
    assert len(result["observations"]) == 6


def test_a_neighbours_incomplete_row_is_not_counted_as_skipped(fake_mast):
    fake_mast["rows"] = [row(None, 20, "SPOC", "neighbour.fits", target=NEIGHBOUR)]
    result = observations.find_observations("TIC 441420236")
    assert result["summary"] == "MAST returned no TESS light curves for TIC 441420236."
    assert not any("Left out" in w for w in result["warnings"])


def test_fresh_rows_get_the_cache_check_and_the_cache_reads_back(fake_mast, isolated_home):
    fake_mast["rows"] = [row(27, 20, "SPOC", "good.fits"), row(0, 20, "SPOC", "sector-zero.fits")]
    first = observations.find_observations("TIC 441420236")
    assert [r["product"] for r in first["observations"]] == ["good.fits"]
    assert "Left out 1 row of the archive answer" in first["warnings"][-1]
    second = observations.find_observations("TIC 441420236")
    assert second["provenance"]["from_cache"] is True
    assert second["observations"] == first["observations"]
    assert fake_mast["search"] == 1


def test_all_rows_skipped_is_not_called_an_empty_answer(fake_mast, isolated_home):
    fake_mast["rows"] = [row(None, 20, "SPOC", f"{i}.fits") for i in range(3)]
    result = observations.find_observations("TIC 441420236")
    assert result["summary"] == (
        "MAST returned 3 TESS light curves for TIC 441420236, but none had a usable sector, cadence and year."
    )
    assert result["warnings"] == ["This answer is not cached, so the next call will search MAST again."]
    assert not cache_file(isolated_home).exists()


@pytest.mark.parametrize("rows", [[], [row(27, 20, "SPOC", "neighbour.fits", target=NEIGHBOUR)]])
def test_empty_result_is_not_cached(fake_mast, isolated_home, rows):
    fake_mast["rows"] = rows
    result = observations.find_observations("TIC 441420236")
    assert result["observations"] == []
    assert result["summary"] == "MAST returned no TESS light curves for TIC 441420236."
    assert "An empty answer is not cached" in result["warnings"][-1]
    assert "does not exist" in result["warnings"][-1]
    assert not cache_file(isolated_home).exists()
    observations.find_observations("TIC 441420236")
    assert fake_mast["search"] == 2


def test_only_unanalysable_rows_warn(fake_mast):
    fake_mast["rows"] = [row(27, 200, "QLP", "hlsp_qlp_tess_ffi_s0027_llc.fits")]
    result = observations.find_observations("TIC 441420236")
    assert any("None of these" in w for w in result["warnings"])


def test_bad_target_never_reaches_mast(fake_mast):
    with pytest.raises(InvalidInput):
        observations.find_observations("../../etc")
    with pytest.raises(observations.NameNotResolved, match="exactly one star"):
        observations.find_observations("Alpha Cen")
    assert fake_mast["search"] == 0


# ---- matplotlib folder ----


def test_matplotlib_dir_goes_under_home(isolated_home, monkeypatch):
    monkeypatch.delenv("MPLCONFIGDIR")
    observations._set_matplotlib_dir()
    assert os.environ["MPLCONFIGDIR"] == str(isolated_home / "matplotlib")
    assert (isolated_home / "matplotlib").is_dir()


def test_matplotlib_dir_chosen_by_the_user_is_kept(isolated_home, tmp_path):
    os.environ["MPLCONFIGDIR"] = str(tmp_path / "mine")
    observations._set_matplotlib_dir()
    assert os.environ["MPLCONFIGDIR"] == str(tmp_path / "mine")


def test_matplotlib_dir_skipped_when_home_cannot_be_made(isolated_home, monkeypatch):
    monkeypatch.delenv("MPLCONFIGDIR")
    isolated_home.write_text("")
    observations._set_matplotlib_dir()
    assert "MPLCONFIGDIR" not in os.environ


# ---- resolve_tic with astroquery faked ----


class Answer:
    def __init__(self, rows=(), error=None):
        self.rows, self.error, self.calls = list(rows), error, []

    def __call__(self, name, **kwargs):
        self.calls.append((name, kwargs))
        if self.error:
            raise self.error
        return self.rows


@pytest.fixture
def catalogs(monkeypatch):
    from astroquery.mast import Catalogs

    def install(answer):
        monkeypatch.setattr(Catalogs, "query_object", answer)
        return answer

    return install


def tic_row(tic, disposition="--", obj_type="STAR"):
    # Same column names as the TIC table astroquery returns (ID, disposition, objType).
    return {"ID": str(tic), "disposition": disposition, "objType": obj_type}


def test_resolve_counts_stars_only(catalogs):
    catalogs(Answer([tic_row(7, obj_type="EXTENDED"), tic_row(TIC)]))
    assert observations.resolve_tic("AU Mic") == TIC


def test_resolve_refuses_a_lone_extended_object(catalogs):
    catalogs(Answer([tic_row(7, obj_type="EXTENDED")]))
    with pytest.raises(observations.NameNotResolved, match="found none"):
        observations.resolve_tic("NGC 4486")


def test_resolve_one_star(catalogs, isolated_home, monkeypatch):
    answer = catalogs(Answer([tic_row(TIC)]))
    monkeypatch.delenv("MPLCONFIGDIR")
    assert observations.resolve_tic("AU Mic") == TIC
    assert os.environ["MPLCONFIGDIR"] == str(isolated_home / "matplotlib")
    name, kwargs = answer.calls[0]
    assert name == "AU Mic"
    assert kwargs == {"catalog": "TIC", "radius": 1 / 3600}


def test_resolve_drops_duplicate_artifact_and_split_rows(catalogs):
    catalogs(Answer([tic_row(1, "DUPLICATE"), tic_row(TIC), tic_row(2, "ARTIFACT"), tic_row(3, "SPLIT")]))
    assert observations.resolve_tic("Proxima Cen") == TIC


@pytest.mark.parametrize(
    ("rows", "found"),
    [([], "found none"), ([tic_row(5), tic_row(TIC)], "found TIC 5, TIC 441420236"), ([tic_row(1, "DUPLICATE")], "found none")],
)
def test_resolve_refuses_zero_or_several_stars(catalogs, rows, found):
    catalogs(Answer(rows))
    with pytest.raises(observations.NameNotResolved, match=found) as caught:
        observations.resolve_tic("Alpha Cen")
    assert "Pass the TIC id instead" in str(caught.value)


def test_unknown_name_asks_for_the_tic_id(catalogs):
    from astroquery.exceptions import ResolverError

    catalogs(Answer(error=ResolverError('Could not resolve "/home/someone/secret" to a sky position.')))
    with pytest.raises(observations.NameNotResolved) as caught:
        observations.resolve_tic("Notastar")
    message = str(caught.value)
    assert "does not know the name 'Notastar'" in message and "Pass the TIC id" in message
    assert "/home" not in message


@pytest.mark.parametrize("error_name", ["ConnectionError", "Timeout", "HTTPError", "QueryTimeout", "RemoteServiceError"])
def test_transport_failure_says_try_again(catalogs, error_name):
    import requests
    from astroquery import exceptions

    error = {
        "ConnectionError": requests.ConnectionError("to /home/someone/.netrc"),
        "Timeout": requests.Timeout("/home/someone"),
        "HTTPError": requests.HTTPError("503 /home/someone"),
        "QueryTimeout": exceptions.TimeoutError("/home/someone"),
        "RemoteServiceError": exceptions.RemoteServiceError("/home/someone"),
    }[error_name]
    catalogs(Answer(error=error))
    with pytest.raises(observations.ArchiveError) as caught:
        observations.resolve_tic("AU Mic")
    message = str(caught.value)
    assert "could not be reached" in message and "Try again later" in message
    assert "Pass the TIC id" not in message and "/home" not in message


def test_unreadable_resolver_answer_is_an_archive_error(catalogs):
    catalogs(Answer([{"ID": None, "disposition": "--"}]))
    with pytest.raises(observations.ArchiveError, match="could not be read"):
        observations.resolve_tic("AU Mic")


# ---- search_mast with lightkurve faked ----


def fake_table():
    from astropy.table import MaskedColumn, Table

    table = Table(
        {
            "target_name": ["441420236", "441420236", "441420236", "441420236"],
            "sequence_number": MaskedColumn([27, 1, 5, 6], mask=[False, False, True, False]),
            "exptime": MaskedColumn([20.0, 1800.0, 120.0, 120.0], mask=[False, False, False, False]),
            "author": ["SPOC", "QLP", "SPOC", "SPOC"],
            "year": MaskedColumn([2020, 2018, 2019, 2019], mask=[False, False, False, True]),
            "productFilename": ["fast.fits", "ffi.fits", "masked-sector.fits", "masked-year.fits"],
        }
    )
    return table


@pytest.fixture
def lightkurve_search(monkeypatch):
    import lightkurve

    def install(result=None, error=None):
        def search(target, **kwargs):
            install.calls.append((target, kwargs))
            if error:
                raise error
            return type("SearchResult", (), {"table": result})()

        install.calls = []
        monkeypatch.setattr(lightkurve, "search_lightcurve", search)
        return install

    return install


def test_search_mast_converts_each_column(lightkurve_search, isolated_home, monkeypatch):
    fake = lightkurve_search(fake_table())
    monkeypatch.delenv("MPLCONFIGDIR")
    rows = observations.search_mast(TIC)
    assert os.environ["MPLCONFIGDIR"] == str(isolated_home / "matplotlib")
    assert fake.calls == [("TIC 441420236", {"mission": "TESS"})]
    t = "441420236"
    assert rows == [
        {"target_name": t, "sector": 27, "cadence_s": 20, "author": "SPOC", "year": 2020, "product": "fast.fits"},
        {"target_name": t, "sector": 1, "cadence_s": 1800, "author": "QLP", "year": 2018, "product": "ffi.fits"},
        # Masked cells come back as None, for find_observations to skip after the TIC filter.
        {"target_name": t, "sector": None, "cadence_s": 120, "author": "SPOC", "year": 2019, "product": "masked-sector.fits"},
        {"target_name": t, "sector": 6, "cadence_s": 120, "author": "SPOC", "year": None, "product": "masked-year.fits"},
    ]
    assert all(type(r[k]) is int for r in rows[:2] for k in ("sector", "cadence_s", "year"))


def test_search_mast_failure_names_only_the_error_class(lightkurve_search):
    lightkurve_search(error=OSError("/home/someone/.lightkurve/cache is broken"))
    with pytest.raises(observations.ArchiveError) as caught:
        observations.search_mast(TIC)
    assert str(caught.value) == "The MAST archive search for TIC 441420236 failed (OSError). Try again later."


def test_every_search_mast_call_reaches_the_archive(monkeypatch):
    """lightkurve memoises search_lightcurve. Fake the layer below the memo, so the real
    decorator is in the path, and check a repeated search is not served from it."""
    import lightkurve
    import lightkurve.search

    calls = []

    def products(target, **kwargs):
        calls.append(target)
        return type("SearchResult", (), {"table": fake_table()})()

    monkeypatch.setattr(lightkurve.search, "_search_products", products)
    lightkurve.search_lightcurve.cache_clear()
    observations.search_mast(TIC)
    observations.search_mast(TIC)
    assert calls == ["TIC 441420236", "TIC 441420236"]
    # The decorated function itself would have answered the second call from its memo.
    lightkurve.search_lightcurve("TIC 1", mission="TESS")
    lightkurve.search_lightcurve("TIC 1", mission="TESS")
    assert calls[2:] == ["TIC 1"]
    lightkurve.search_lightcurve.cache_clear()


@pytest.mark.parametrize("cell", ["masked", "nan", "inf", "text", "none"])
def test_number_refuses_masked_and_non_finite_cells(cell):
    import warnings

    import numpy as np

    value = {"masked": np.ma.masked, "nan": np.float64("nan"), "inf": float("inf"), "text": "x", "none": None}[cell]
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # the masked check must not lean on float() of a masked cell
        assert observations._number(value) is None
    assert observations._number(np.int64(27)) == 27.0


def test_search_mast_unreadable_table_is_an_archive_error(lightkurve_search):
    from astropy.table import Table

    lightkurve_search(Table({"something": [1]}))
    with pytest.raises(observations.ArchiveError, match="KeyError"):
        observations.search_mast(TIC)
