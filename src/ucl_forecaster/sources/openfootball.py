"""Parse openfootball data (public domain, CC0).

Two formats are handled:

* ``openfootball/champions-league``: Football.TXT files (``2025-26/cl.txt``), a plain-text
  format meant for humans. Parsed line by line below.
* ``openfootball/football.json``: domestic leagues as JSON (``2025-26/en.1.json``).

Football.TXT score notation, as seen in the 2011-12 to 2025-26 files::

    2-1 (1-0)                      full time 2-1, half time 1-0
    0-0                            full time only
    3-2 a.e.t. (3-0, 1-0)          3-2 after extra time; 3-0 after 90 min; 1-0 at half time
    4-3 pen. 1-1 a.e.t. (1-1, 0-1) shootout 4-3; 1-1 after 120; 1-1 after 90; 0-1 at HT
    8-7 pen. 0-0 a.e.t. (0-0)      single bracket after a.e.t. = the 90-minute score
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import requests

from ..models import Match

log = logging.getLogger(__name__)

RAW_BASE = "https://raw.githubusercontent.com/openfootball"
UCL_REPO = "champions-league"
DOMESTIC_REPO = "football.json"

# Seasons with a cl.txt in openfootball/champions-league (checked Dec 20, 2026).
UCL_SEASONS = [f"{y}-{(y + 1) % 100:02d}" for y in range(2011, 2026)]

MONTHS = {
    m: i
    for i, m in enumerate(
        ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"], 1
    )
}

_DATE_RE = re.compile(
    r"^\s*(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun)\s+(?P<mon>[A-Z][a-z]{2})\s+(?P<day>\d{1,2})"
    r"(?:\s+(?P<year>\d{4}))?\s*$"
)
_MATCH_RE = re.compile(
    r"^\s+(?:(?P<time>\d{1,2}:\d{2})\s+)?"
    r"(?P<home>\S.*?)\s+v\s+(?P<away>\S.*?)"
    r"(?:\s+(?P<score>(?:\d+-\d+\s+pen\.\s+)?\d+-\d+.*?))?\s*$"
)
_SCORE_RE = re.compile(
    r"^(?:(?P<ph>\d+)-(?P<pa>\d+)\s+pen\.\s+)?"
    r"(?P<h>\d+)-(?P<a>\d+)"
    r"(?P<aet>\s+a\.e\.t\.)?"
    r"(?:\s+\((?P<b1h>\d+)-(?P<b1a>\d+)(?:,\s*(?P<b2h>\d+)-(?P<b2a>\d+))?\))?$"
)
_TEAM_RE = re.compile(r"^(?P<name>.+?)\s+\((?P<country>[A-Z]{3})\)$")
_SEASON_TITLE_RE = re.compile(r"(\d{4})/(\d{2})")


class ParseError(ValueError):
    pass


@dataclass
class ParseResult:
    matches: list[Match] = field(default_factory=list)
    skipped_lines: list[tuple[int, str]] = field(default_factory=list)


@dataclass(frozen=True)
class Score:
    home: int
    away: int
    home_ht: int | None = None
    away_ht: int | None = None
    home_aet: int | None = None
    away_aet: int | None = None
    home_pens: int | None = None
    away_pens: int | None = None


def parse_score(text: str) -> Score:
    """Parse a Football.TXT score. The returned ``home``/``away`` is always the 90-minute score."""
    m = _SCORE_RE.match(text.strip())
    if not m:
        raise ParseError(f"unrecognised score: {text!r}")
    extra_time = m["aet"] is not None
    g = {k: int(v) if v is not None else None for k, v in m.groupdict().items() if k != "aet"}
    pens = (g["ph"], g["pa"]) if g["ph"] is not None else (None, None)
    went_to_et = extra_time or g["ph"] is not None

    if not went_to_et:
        return Score(int(m["h"]), int(m["a"]), g["b1h"], g["b1a"])

    # Extra time: the leading score is after 120 minutes, the bracket starts with the 90' score.
    if g["b1h"] is None or g["b1a"] is None:
        # No 90-minute score given. Can't recover it, so refuse rather than guess.
        raise ParseError(f"extra-time score without a 90-minute score: {text!r}")
    return Score(
        home=g["b1h"],
        away=g["b1a"],
        home_ht=g["b2h"],
        away_ht=g["b2a"],
        home_aet=g["h"],
        away_aet=g["a"],
        home_pens=pens[0],
        away_pens=pens[1],
    )


def split_team(text: str) -> tuple[str, str | None]:
    """'Real Madrid CF (ESP)' -> ('Real Madrid CF', 'ESP')."""
    text = text.strip()
    m = _TEAM_RE.match(text)
    return (m["name"], m["country"]) if m else (text, None)


def _is_neutral(season: str, stage: str, d: date) -> bool:
    if stage.split(",")[-1].strip() == "Final":
        return True
    # 2019-20 was finished as a single-leg tournament in Lisbon from the quarter-finals on.
    return season == "2019-20" and d >= date(2020, 8, 12)


def parse_cl_txt(text: str, season: str | None = None, strict: bool = False) -> ParseResult:
    """Parse one Football.TXT Champions League file.

    ``season`` (e.g. ``"2025-26"``) is read from the ``= ... 2025/26`` title if not given.
    Unknown lines are skipped and reported; with ``strict=True`` they raise instead.
    """
    result = ParseResult()
    stage = ""
    current: date | None = None
    season_start: date | None = None
    start_year = int(season[:4]) if season is not None else None

    for lineno, raw in enumerate(text.splitlines(), 1):
        line = raw.rstrip()
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("="):
            t = _SEASON_TITLE_RE.search(stripped)
            if t and season is None:
                season = f"{t[1]}-{t[2]}"
                start_year = int(t[1])
            continue
        if stripped.startswith("▪"):
            stage = stripped.lstrip("▪").strip()
            continue
        if stripped.startswith("("):  # goal scorers, e.g. "(Neymar 71'; Diego 56')"
            continue

        dm = _DATE_RE.match(line)
        if dm:
            month, day = MONTHS[dm["mon"]], int(dm["day"])
            if dm["year"]:
                current = date(int(dm["year"]), month, day)
            else:
                if start_year is None:
                    raise ParseError(f"line {lineno}: date before the season is known")
                # Years are only written now and then, and old group-stage files restart
                # at September for every group, so "keep the last year" is wrong. A season
                # runs Jul-Jun, which settles it, except 2019-20 (finished in Aug 2020).
                # Group/league play never starts before September, so a Jul/Aug date after
                # the season has started belongs to the following summer.
                current = date(start_year + (month < 7), month, day)
                if month in (7, 8) and season_start and season_start.month >= 9:
                    current = current.replace(year=current.year + 1)
            season_start = season_start or current
            continue

        mm = _MATCH_RE.match(line.split(" @ ")[0])  # drop optional "@ venue"
        if mm and current is not None:
            home, hc = split_team(mm["home"])
            away, ac = split_team(mm["away"])
            score = parse_score(mm["score"]) if mm["score"] else None
            result.matches.append(
                Match(
                    source="openfootball",
                    competition="UCL",
                    season=season or "",
                    stage=stage,
                    date=current,
                    home_team=home,
                    away_team=away,
                    home_country=hc,
                    away_country=ac,
                    home_goals=score.home if score else None,
                    away_goals=score.away if score else None,
                    home_goals_ht=score.home_ht if score else None,
                    away_goals_ht=score.away_ht if score else None,
                    home_goals_aet=score.home_aet if score else None,
                    away_goals_aet=score.away_aet if score else None,
                    home_pens=score.home_pens if score else None,
                    away_pens=score.away_pens if score else None,
                    neutral=_is_neutral(season or "", stage, current),
                )
            )
            continue

        if strict:
            raise ParseError(f"line {lineno}: cannot parse {line!r}")
        log.warning("skipping line %d: %r", lineno, line)
        result.skipped_lines.append((lineno, line))

    return result


# --- football.json (domestic leagues) -------------------------------------------------------

# openfootball file code -> (our competition code, country code used in cl.txt)
LEAGUES = {
    "en.1": ("ENG1", "ENG"),
    "es.1": ("ESP1", "ESP"),
    "de.1": ("GER1", "GER"),
    "it.1": ("ITA1", "ITA"),
    "fr.1": ("FRA1", "FRA"),
    "pt.1": ("POR1", "POR"),
    "nl.1": ("NED1", "NED"),
}


def _pair(v: object) -> tuple[int, int] | None:
    if isinstance(v, list | tuple) and len(v) == 2 and all(isinstance(x, int) for x in v):
        return int(v[0]), int(v[1])
    return None


def parse_football_json(data: dict, league: str, season: str) -> list[Match]:
    """Parse one football.json league file, e.g. ``2025-26/en.1.json``."""
    comp, country = LEAGUES.get(league, (league.upper().replace(".", ""), None))
    out: list[Match] = []
    for m in data.get("matches", []):
        raw = m.get("score")
        ft = ht = et = pens = None
        if isinstance(raw, dict):
            ft, ht = _pair(raw.get("ft")), _pair(raw.get("ht"))
            et, pens = _pair(raw.get("et")), _pair(raw.get("p"))
        else:
            # GUESS: a bare [h, a] list. Every case seen (27 in en.1 2025-26) is a real 0-0,
            # so it is read as the full-time score.
            ft = _pair(raw)
        out.append(
            Match(
                source="openfootball",
                competition=comp,
                season=season,
                stage=str(m.get("round", "")),
                date=date.fromisoformat(m["date"]),
                home_team=m["team1"],
                away_team=m["team2"],
                home_country=country,
                away_country=country,
                home_goals=ft[0] if ft else None,
                away_goals=ft[1] if ft else None,
                home_goals_ht=ht[0] if ht else None,
                away_goals_ht=ht[1] if ht else None,
                home_goals_aet=et[0] if et else None,
                away_goals_aet=et[1] if et else None,
                home_pens=pens[0] if pens else None,
                away_pens=pens[1] if pens else None,
            )
        )
    return out


# --- download with a local cache ---------------------------------------------------------------


def _fetch(url: str, dest: Path, session: requests.Session, refresh: bool) -> str:
    if dest.exists() and not refresh:
        return dest.read_text(encoding="utf-8")
    log.info("GET %s", url)
    resp = session.get(url, timeout=30)
    resp.raise_for_status()
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(resp.text, encoding="utf-8")
    return resp.text


def load_ucl(
    raw_dir: Path,
    seasons: Iterable[str] = UCL_SEASONS,
    refresh: bool = False,
    session: requests.Session | None = None,
) -> Iterator[Match]:
    session = session or requests.Session()
    for s in seasons:
        text = _fetch(
            f"{RAW_BASE}/{UCL_REPO}/master/{s}/cl.txt",
            raw_dir / "openfootball" / "champions-league" / s / "cl.txt",
            session,
            refresh,
        )
        res = parse_cl_txt(text, season=s)
        if res.skipped_lines:
            log.warning("%s: skipped %d unparsed lines", s, len(res.skipped_lines))
        yield from res.matches


def load_domestic(
    raw_dir: Path,
    seasons: Iterable[str],
    leagues: Iterable[str] = LEAGUES,
    refresh: bool = False,
    session: requests.Session | None = None,
) -> Iterator[Match]:
    session = session or requests.Session()
    for s in seasons:
        for lg in leagues:
            try:
                text = _fetch(
                    f"{RAW_BASE}/{DOMESTIC_REPO}/master/{s}/{lg}.json",
                    raw_dir / "openfootball" / "football.json" / s / f"{lg}.json",
                    session,
                    refresh,
                )
            except requests.HTTPError as e:
                log.warning("no %s for %s (%s)", lg, s, e)
                continue
            yield from parse_football_json(json.loads(text), lg, s)
