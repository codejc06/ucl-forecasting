import pytest

from ucl_forecaster.teams import TeamRegistry, build_name_map, normalize, normalize_country


@pytest.mark.parametrize(
    "raw, norm",
    [
        ("Club Atlético de Madrid", "atletico madrid"),
        ("Atlético Madrid", "atletico madrid"),
        ("FK Bodø/Glimt", "bodo glimt"),
        ("1. FC Union Berlin", "union berlin"),
        ("Bayer 04 Leverkusen", "bayer leverkusen"),
        ("FC København", "kobenhavn"),
        ("Real Madrid CF", "real madrid"),
        ("AS Roma", "roma"),
    ],
)
def test_normalize(raw, norm):
    assert normalize(raw) == norm


def test_country_codes():
    assert normalize_country("DEU") == "GER"  # ISO (football-data) -> FIFA (openfootball)
    assert normalize_country("MCO") == "FRA"  # Monaco plays in France
    assert normalize_country(None) is None


@pytest.fixture
def reg():
    return TeamRegistry.from_alias_csv()


def test_curated_aliases(reg):
    assert reg.resolve("SL Benfica", "POR").team_id == "benfica"
    assert reg.resolve("Sport Lisboa e Benfica", "POR").team_id == "benfica"
    assert reg.resolve("Inter", "ITA").team_id == "inter"
    assert reg.resolve("PSV Eindhoven", "NED").method == "alias"


def test_exact_after_normalising(reg):
    first = reg.resolve("Real Madrid CF", "ESP")
    assert first.method == "new"
    again = reg.resolve("Real Madrid", "ESP")
    assert (again.team_id, again.method) == (first.team_id, "exact")


def test_monaco_listed_under_two_countries(reg):
    a = reg.resolve("AS Monaco FC", "MCO")
    b = reg.resolve("AS Monaco", "FRA")
    assert a.team_id == b.team_id


def test_fuzzy_within_country(reg):
    reg.resolve("Ferencvárosi TC", "HUN")
    r = reg.resolve("Ferencvaros TC", "HUN")
    assert r.method == "fuzzy" and r.team_id == "ferencvarosi-tc"


def test_fuzzy_never_crosses_countries(reg):
    reg.resolve("Dinamo Zagreb", "CRO")
    r = reg.resolve("Dinamo Zagrab", "SRB")  # typo, but another country
    assert r.method == "new" and r.team_id != "dinamo-zagreb"


def test_fuzzy_needs_a_clear_winner(reg):
    reg.resolve("Sparta Praha", "CZE")
    reg.resolve("Slavia Praha", "CZE")
    # Equally close to both (0.88 each), so it must not pick one.
    assert reg.resolve("Sparvia Praha", "CZE").method == "new"


def test_same_name_different_country_gets_distinct_ids(reg):
    a = reg.resolve("Dinamo", "CRO")
    b = reg.resolve("Dinamo", "ROU")
    assert a.team_id != b.team_id


def test_build_name_map_dedupes(reg):
    rows = build_name_map(
        reg,
        [
            ("of", "Juventus FC", "ITA"),
            ("of", "Juventus FC", "ITA"),
            ("of", "Juventus", "ITA"),
            ("fd", "TBD", None),
        ],
    )
    assert [r.raw_name for r in rows] == ["Juventus FC", "Juventus"]
    assert len({r.team_id for r in rows}) == 1


def test_prefix_match(reg):
    reg.resolve("AZ Alkmaar", "NED")
    r = reg.resolve("AZ", "NED")
    assert (r.team_id, r.method) == ("az-alkmaar", "prefix")


def test_prefix_ignores_leading_words(reg):
    """Real bug caught in review: 'AS Roma' was merged into 'Lazio Roma'."""
    assert reg.resolve("AC Milan", "ITA").team_id != "inter"
    assert reg.resolve("AS Roma", "ITA").team_id != "lazio"
    reg.resolve("RCD Espanyol Barcelona", "ESP")
    assert reg.resolve("FC Barcelona", "ESP").method == "new"


def test_prefix_needs_single_candidate(reg):
    reg.resolve("Sporting Clube de Portugal", "POR")
    reg.resolve("Sporting Clube de Braga", "POR")
    assert reg.resolve("Sporting", "POR").method == "new"


def test_paris_fc_is_not_psg(reg):
    reg.resolve("Paris Saint-Germain FC", "FRA")
    assert reg.resolve("Paris FC", "FRA").team_id == "paris-fc"


def test_the_two_vitorias_stay_apart(reg):
    # football-data.org calls the Guimarães club just "Vitória SC". That once merged both clubs.
    guimaraes = reg.resolve("Vitória SC", "POR").team_id
    assert reg.resolve("Vitória Guimarães", "POR").team_id == guimaraes
    assert reg.resolve("Vitória Setúbal", "POR").team_id != guimaraes
