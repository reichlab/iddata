"""Unit tests for the PopulationData ancillary source. These use no network access.

Coverage of the real S3 loads lives in tests/iddata/integration/test_population.py.
"""

import datetime
import io

import pytest

from iddata.ancillary import population
from iddata.ancillary.population import _all_seasons, _fetch_bytes


@pytest.mark.parametrize("as_of, season_expected", [
    # rollover falls on epiweek 30 -> 31, which lands a day later than usual in 2026
    (datetime.date(2026, 8, 1), "2025/26"),  # still epiweek 30: previous season
    (datetime.date(2026, 8, 2), "2026/27"),  # epiweek 31: new season begins
    (datetime.date(2027, 1, 15), "2026/27"),  # mid-season, after new year
])
def test_all_seasons(as_of, season_expected):
    seasons = _all_seasons(as_of)

    assert seasons[0] == "1997/98"
    assert seasons[-1] == season_expected
    assert len(seasons) == len(set(seasons))  # no duplicates
    assert seasons == sorted(seasons)  # strictly increasing


def test_all_seasons_defaults_to_today(monkeypatch):
    class _FakeDate(datetime.date):
        @classmethod
        def today(cls):
            return datetime.date(2026, 8, 2)

    monkeypatch.setattr(population, "date", _FakeDate)

    assert _all_seasons() == _all_seasons(datetime.date(2026, 8, 2))


@pytest.fixture
def clear_fetch_cache():
    _fetch_bytes.cache_clear()
    yield
    _fetch_bytes.cache_clear()


def test_fetch_bytes_downloads_each_url_once(monkeypatch, clear_fetch_cache):
    requested = []

    def fake_urlopen(url, timeout):
        requested.append(url)
        return io.BytesIO(f"contents of {url}".encode())

    monkeypatch.setattr(population.urllib.request, "urlopen", fake_urlopen)

    assert _fetch_bytes("https://example.com/a.csv") == b"contents of https://example.com/a.csv"
    assert _fetch_bytes("https://example.com/a.csv") == b"contents of https://example.com/a.csv"
    assert _fetch_bytes("https://example.com/b.csv") == b"contents of https://example.com/b.csv"
    assert requested == ["https://example.com/a.csv", "https://example.com/b.csv"]


def test_hsa_populations_from_csv_crosswalk(monkeypatch):
    crosswalk = (
        "hsa_id,hsa_name,state_county,fips\n"
        " 1,A,AL: Autauga,1001\n"     # whitespace in id and unpadded FIPS are cleaned up
        "1,A,AL: Baldwin,01003\n"
        "2,B,AK: Wade Hampton,02270\n"  # stale FIPS, replaced by 02158
        "3,C,CT: Fairfield,09001\n"     # CT: population comes from the 2010-2019 file
        "9,Z,AK: placeholder,02999\n"   # placeholder county code, dropped
    )
    county_recent = (
        "STATE,COUNTY,POPESTIMATE2023\n"
        "01,000,999999\n"  # state total row, ignored
        "01,001,100\n"
        "01,003,50\n"
        "02,158,10\n"
        "09,110,7777\n"    # CT planning region, not in the crosswalk
        "15,001,200\n"
    )
    county_2010_2019 = (
        "STATE,COUNTY,POPESTIMATE2019\n"
        "01,001,999999\n"  # non-CT rows are taken from the recent file instead
        "09,001,300\n"
    )
    files = {
        population._SEER_HSA_CROSSWALK_URL: crosswalk,
        population._CENSUS_COUNTY_URL: county_recent,
        population._CENSUS_COUNTY_2010_2019_URL: county_2010_2019,
    }
    monkeypatch.setattr(population, "_fetch_bytes", lambda url: files[url].encode("latin-1"))

    hsa = population._load_hsa_populations(datetime.date(2024, 1, 15))
    pop = hsa[hsa["season"] == "2023/24"].set_index("location")["pop"].to_dict()

    assert pop == {"1": 150, "2": 10, "3": 300, "996": 10, "997": 200}
    assert (hsa["agg_level"] == "hsa").all()
