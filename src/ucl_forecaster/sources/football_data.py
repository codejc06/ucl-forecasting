"""football-data.org v4 client, for the 2026-27 season that openfootball doesn't cover yet.

Free tier: Champions League + major leagues, 10 calls/minute, delayed scores.
The API key comes from the environment (FOOTBALL_DATA_API_KEY, see .env.example). It is
sent only in the X-Auth-Token header and never logged or written to the cache.

Docs: https://docs.football-data.org/general/v4/
"""

from __future__ import annotations

import json
import logging
import time
from collections import deque
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

import requests

from ..models import Match
from ..teams import normalize_country

log = logging.getLogger(__name__)

BASE_URL = "https://api.football-data.org/v4"

# football-data.org competition code -> ours. CL is the Champions League.
COMPETITIONS = {
    "CL": "UCL",
    "PL": "ENG1",
    "PD": "ESP1",
    "BL1": "GER1",
    "SA": "ITA1",
    "FL1": "FRA1",
    "PPL": "POR1",
    "DED": "NED1",
}

STAGES = {
    "LEAGUE_STAGE": "League",
    "PLAYOFFS": "Playoffs",
    "LAST_16": "Round of 16",
    "QUARTER_FINALS": "Quarterfinals",
    "SEMI_FINALS": "Semifinals",
    "FINAL": "Final",
}


class FootballDataError(RuntimeError):
    pass


class RateLimiter:
    """At most ``calls`` requests in any rolling ``period`` seconds."""

    def __init__(
        self,
        calls: int,
        period: float = 60.0,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.calls, self.period = calls, period
        self._clock, self._sleep = clock, sleep
        self._stamps: deque[float] = deque()

    def wait(self) -> None:
        now = self._clock()
        while self._stamps and now - self._stamps[0] >= self.period:
            self._stamps.popleft()
        if len(self._stamps) >= self.calls:
            delay = self.period - (now - self._stamps[0])
            log.info("rate limit: sleeping %.1fs", delay)
            self._sleep(delay)
            self._stamps.popleft()
        self._stamps.append(self._clock())


class FootballDataClient:
    def __init__(
        self,
        api_key: str,
        cache_dir: Path | None = None,
        calls_per_minute: int = 10,
        session: requests.Session | None = None,
        limiter: RateLimiter | None = None,
        max_retries: int = 3,
        sleep: Callable[[float], None] = time.sleep,
    ):
        if not api_key:
            raise ValueError("api_key is required")
        self._session = session or requests.Session()
        self._session.headers["X-Auth-Token"] = api_key
        self._cache_dir = cache_dir
        self._limiter = limiter or RateLimiter(calls_per_minute)
        self._max_retries = max_retries
        self._sleep = sleep

    def __repr__(self) -> str:  # never show the key
        return f"FootballDataClient(cache_dir={self._cache_dir!r})"

    # -- HTTP ------------------------------------------------------------------------------

    def _cache_path(self, path: str, params: dict[str, Any]) -> Path | None:
        if self._cache_dir is None:
            return None
        suffix = "_".join(f"{k}-{v}" for k, v in sorted(params.items()))
        name = path.strip("/").replace("/", "__") + (f"__{suffix}" if suffix else "")
        return self._cache_dir / "football-data" / f"{name}.json"

    def get(
        self, path: str, params: dict[str, Any] | None = None, max_age: float | None = 6 * 3600
    ) -> dict[str, Any]:
        """GET ``path`` (e.g. ``/competitions/CL/matches``), using the disk cache if it is
        younger than ``max_age`` seconds. ``max_age=None`` means always use the cache."""
        params = params or {}
        cache = self._cache_path(path, params)
        if cache and cache.exists():
            age = time.time() - cache.stat().st_mtime
            if max_age is None or age < max_age:
                return json.loads(cache.read_text(encoding="utf-8"))

        for attempt in range(self._max_retries + 1):
            self._limiter.wait()
            resp = self._session.get(BASE_URL + path, params=params, timeout=30)
            if resp.status_code == 429 and attempt < self._max_retries:
                wait = float(resp.headers.get("X-RequestCounter-Reset", 60))
                log.warning("429 from football-data.org, retrying in %.0fs", wait)
                self._sleep(wait)
                continue
            if resp.status_code >= 500 and attempt < self._max_retries:
                wait = 10.0 * 3**attempt  # their server had a problem: it is usually brief
                log.warning("%d from football-data.org, retrying in %.0fs", resp.status_code, wait)
                self._sleep(wait)
                continue
            if resp.status_code in (401, 403):
                raise FootballDataError(
                    f"{resp.status_code} from football-data.org: check FOOTBALL_DATA_API_KEY "
                    "and that your plan covers this competition/season"
                )
            if not resp.ok:
                raise FootballDataError(f"{resp.status_code} for {path}: {resp.text[:200]}")
            data = resp.json()
            if cache:
                cache.parent.mkdir(parents=True, exist_ok=True)
                cache.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
            return data
        raise FootballDataError(f"gave up on {path} after {self._max_retries} retries")

    # -- endpoints -------------------------------------------------------------------------

    def matches(self, competition: str = "CL", season: int = 2026, **kw: Any) -> dict[str, Any]:
        """``season`` is the starting year: 2026 means 2026-27."""
        return self.get(f"/competitions/{competition}/matches", {"season": season}, **kw)

    def teams(self, competition: str = "CL", season: int = 2026, **kw: Any) -> dict[str, Any]:
        return self.get(f"/competitions/{competition}/teams", {"season": season}, **kw)


# -- parsing ---------------------------------------------------------------------------------


def _side(d: dict[str, Any] | None, side: str) -> int | None:
    """Score halves are {"home": 1, "away": 0}; the docs' older example uses homeTeam/awayTeam."""
    if not d:
        return None
    v = d.get(side, d.get(f"{side}Team"))
    return int(v) if v is not None else None


def parse_score(score: dict[str, Any]) -> dict[str, int | None]:
    """Turn a v4 ``score`` object into our fields; goals are always the 90-minute score.

    In v4 ``fullTime`` is the *final* tally, so after a shootout it includes the penalties
    (docs example: regularTime 1-1, extraTime 0-0, penalties 6-5, fullTime 7-6).
    """
    duration = score.get("duration") or "REGULAR"
    ft, ht = score.get("fullTime"), score.get("halfTime")
    reg, et, pens = score.get("regularTime"), score.get("extraTime"), score.get("penalties")

    out: dict[str, int | None] = {
        k: None
        for k in (
            "home_goals",
            "away_goals",
            "home_goals_ht",
            "away_goals_ht",
            "home_goals_aet",
            "away_goals_aet",
            "home_pens",
            "away_pens",
        )
    }
    out["home_goals_ht"], out["away_goals_ht"] = _side(ht, "home"), _side(ht, "away")

    if duration == "REGULAR":
        out["home_goals"], out["away_goals"] = _side(ft, "home"), _side(ft, "away")
        return out

    if not reg:
        raise FootballDataError(f"{duration} match without regularTime: {score}")
    out["home_goals"], out["away_goals"] = _side(reg, "home"), _side(reg, "away")
    eh, ea = _side(et, "home") or 0, _side(et, "away") or 0
    out["home_goals_aet"] = out["home_goals"] + eh  # type: ignore[operator]
    out["away_goals_aet"] = out["away_goals"] + ea  # type: ignore[operator]
    if duration == "PENALTY_SHOOTOUT":
        out["home_pens"], out["away_pens"] = _side(pens, "home"), _side(pens, "away")
    return out


def team_countries(teams_payload: dict[str, Any]) -> dict[int, str | None]:
    """Team id -> country code, from a /competitions/{c}/teams response. Codes are translated to
    the ones openfootball uses, so that "DEU" and "GER" stay one country in the models."""
    return {
        t["id"]: normalize_country((t.get("area") or {}).get("code"))
        for t in teams_payload.get("teams", [])
    }


def _season_label(payload: dict[str, Any], fallback: int) -> str:
    start = (payload.get("filters") or {}).get("season") or fallback
    start = int(str(start)[:4])
    return f"{start}-{(start + 1) % 100:02d}"


def parse_matches(
    payload: dict[str, Any], countries: dict[int, str | None] | None = None, season: int = 2026
) -> list[Match]:
    countries = countries or {}
    comp_code = (payload.get("competition") or {}).get("code", "CL")
    comp = COMPETITIONS.get(comp_code, comp_code)
    label = _season_label(payload, season)
    out: list[Match] = []
    for m in payload.get("matches", []):
        finished = m.get("status") in ("FINISHED", "AWARDED")
        goals = (
            parse_score(m.get("score") or {})
            if finished
            else {"home_goals": None, "away_goals": None}
        )
        stage = STAGES.get(m.get("stage", ""), m.get("stage", ""))
        if m.get("matchday") and stage in ("League", "Playoffs"):
            stage = f"{stage}, Matchday {m['matchday']}"
        home, away = m["homeTeam"], m["awayTeam"]
        kickoff = datetime.fromisoformat(m["utcDate"].replace("Z", "+00:00"))
        out.append(
            Match(
                source="football-data",
                competition=comp,
                season=label,
                stage=stage,
                date=kickoff.date(),
                # Knockout fixtures can exist before the draw, with null teams.
                home_team=home.get("name") or "TBD",
                away_team=away.get("name") or "TBD",
                home_country=countries.get(home.get("id")),
                away_country=countries.get(away.get("id")),
                neutral=m.get("stage") == "FINAL",
                source_id=str(m["id"]),
                kickoff=kickoff.isoformat(),
                **goals,  # type: ignore[arg-type]
            )
        )
    return out
