import json

import pytest

from ucl_forecaster.config import MissingApiKeyError, load_settings
from ucl_forecaster.sources import football_data as fd

KEY = "test-key-not-real"


def payload():
    return {
        "filters": {"season": "2026"},
        "competition": {"code": "CL"},
        "matches": [
            {
                "id": 1,
                "utcDate": "2026-09-15T19:00:00Z",
                "status": "FINISHED",
                "stage": "LEAGUE_STAGE",
                "matchday": 1,
                "homeTeam": {"id": 86, "name": "Real Madrid CF"},
                "awayTeam": {"id": 5, "name": "FC Bayern München"},
                "score": {
                    "duration": "REGULAR",
                    "fullTime": {"home": 2, "away": 1},
                    "halfTime": {"home": 1, "away": 0},
                },
            },
            {
                "id": 2,
                "utcDate": "2027-01-27T20:00:00Z",
                "status": "TIMED",
                "stage": "LEAGUE_STAGE",
                "matchday": 8,
                "homeTeam": {"id": 5, "name": "FC Bayern München"},
                "awayTeam": {"id": 86, "name": "Real Madrid CF"},
                "score": {"duration": "REGULAR", "fullTime": {"home": None, "away": None}},
            },
            {
                "id": 3,
                "utcDate": "2027-05-29T19:00:00Z",
                "status": "SCHEDULED",
                "stage": "FINAL",
                "homeTeam": {"id": None, "name": None},
                "awayTeam": {"id": None, "name": None},
                "score": {},
            },
        ],
    }


def test_parse_matches():
    a, b, c = fd.parse_matches(payload(), {86: "ESP", 5: "DEU"})
    assert (a.competition, a.season, a.stage) == ("UCL", "2026-27", "League, Matchday 1")
    assert (a.home_goals, a.away_goals, a.home_goals_ht, a.home_country) == (2, 1, 1, "ESP")
    assert not b.played
    assert c.home_team == "TBD" and c.neutral


def test_shootout_uses_regular_time_not_full_time():
    # Example from https://docs.football-data.org/general/v4/overtime.html
    # (uses the docs' homeTeam/awayTeam keys; live responses use home/away).
    s = fd.parse_score(
        {
            "duration": "PENALTY_SHOOTOUT",
            "fullTime": {"homeTeam": 7, "awayTeam": 6},
            "halfTime": {"homeTeam": 1, "awayTeam": 1},
            "regularTime": {"homeTeam": 1, "awayTeam": 1},
            "extraTime": {"homeTeam": 0, "awayTeam": 0},
            "penalties": {"homeTeam": 6, "awayTeam": 5},
        }
    )
    assert (s["home_goals"], s["away_goals"]) == (1, 1)
    assert (s["home_goals_aet"], s["away_goals_aet"]) == (1, 1)
    assert (s["home_pens"], s["away_pens"]) == (6, 5)


def test_extra_time_adds_to_regular_time():
    s = fd.parse_score(
        {
            "duration": "EXTRA_TIME",
            "fullTime": {"home": 3, "away": 2},
            "regularTime": {"home": 2, "away": 2},
            "extraTime": {"home": 1, "away": 0},
        }
    )
    assert (s["home_goals"], s["home_goals_aet"], s["away_goals_aet"]) == (2, 3, 2)
    assert s["home_pens"] is None


class FakeResp:
    def __init__(self, status, body=None, headers=None):
        self.status_code, self._body, self.headers = status, body or {}, headers or {}
        self.ok = 200 <= status < 300
        self.text = json.dumps(self._body)

    def json(self):
        return self._body


class FakeSession:
    def __init__(self, responses):
        self.headers, self.calls, self._r = {}, [], list(responses)

    def get(self, url, params=None, timeout=None):
        self.calls.append((url, params))
        return self._r.pop(0)


def test_client_sends_key_retries_429_and_caches(tmp_path):
    sess = FakeSession(
        [FakeResp(429, headers={"X-RequestCounter-Reset": "2"}), FakeResp(200, payload())]
    )
    slept = []
    c = fd.FootballDataClient(
        KEY, cache_dir=tmp_path, session=sess, sleep=slept.append, limiter=fd.RateLimiter(100)
    )
    assert c.matches("CL", 2026)["filters"]["season"] == "2026"
    assert sess.headers["X-Auth-Token"] == KEY
    assert slept == [2.0]
    assert sess.calls[0] == (fd.BASE_URL + "/competitions/CL/matches", {"season": 2026})
    # Second call is served from disk; the key never lands in the cache or the repr.
    c.matches("CL", 2026)
    assert len(sess.calls) == 2
    for f in tmp_path.rglob("*.json"):
        assert KEY not in f.read_text()
    assert KEY not in repr(c)


def test_client_waits_out_a_server_problem_but_not_forever():
    slept = []

    def client(responses):
        return fd.FootballDataClient(
            KEY, session=FakeSession(responses), sleep=slept.append, limiter=fd.RateLimiter(100)
        )

    assert client([FakeResp(500), FakeResp(200, payload())]).matches("SA", 2026)
    assert slept == [10.0]
    with pytest.raises(fd.FootballDataError, match="500"):
        client([FakeResp(500)] * 4).matches("SA", 2026)


def test_client_explains_auth_errors(tmp_path):
    c = fd.FootballDataClient(
        KEY, session=FakeSession([FakeResp(403)]), limiter=fd.RateLimiter(100)
    )
    with pytest.raises(fd.FootballDataError, match="FOOTBALL_DATA_API_KEY"):
        c.matches()


def test_rate_limiter_waits_when_window_full():
    t = [0.0]
    slept = []

    def sleep(d):
        slept.append(d)
        t[0] += d

    rl = fd.RateLimiter(2, 60, clock=lambda: t[0], sleep=sleep)
    rl.wait()
    t[0] = 10
    rl.wait()
    t[0] = 20
    rl.wait()  # third call within 60s of the first -> wait until t=60
    assert slept == [40.0]


def test_missing_key_message(monkeypatch, tmp_path):
    monkeypatch.delenv("FOOTBALL_DATA_API_KEY", raising=False)
    s = load_settings(env_file=tmp_path / "nope.env")
    with pytest.raises(MissingApiKeyError, match=".env.example"):
        s.require_api_key()


def test_key_read_from_env_file(monkeypatch, tmp_path):
    monkeypatch.delenv("FOOTBALL_DATA_API_KEY", raising=False)
    env = tmp_path / ".env"
    env.write_text("FOOTBALL_DATA_API_KEY=abc123\n")
    assert load_settings(env_file=env).require_api_key() == "abc123"


def test_country_codes_match_the_history():
    teams = {"teams": [{"id": 5, "area": {"code": "DEU"}}, {"id": 9, "area": None}]}
    assert fd.team_countries(teams) == {5: "GER", 9: None}
