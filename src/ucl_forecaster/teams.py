"""Give every club one id across sources and seasons.

The same club is spelled many ways: openfootball alone has "Real Madrid" (2011-2023) and
"Real Madrid CF" (2023-), "SL Benfica" and "Sport Lisboa e Benfica", "Inter" and
"FC Internazionale Milano". football-data.org adds its own spellings. The model needs one
row per club, so a name is resolved in this order:

1. **alias**: the curated table in ``data/team_aliases.csv`` (hand-checked).
2. **exact**: same name after normalising (accents, "FC"/"CF"/"AS"..., numbers, punctuation).
3. **fuzzy**: close string match *within the same country*, only if one candidate is clearly
   best.
4. **prefix**: one name is the other with words added at the end ("AZ" / "AZ Alkmaar"),
   again only within a country and only if there is a single candidate.
5. **new**: otherwise it's a new club.

Fuzzy and prefix matches are written to ``team_review.csv`` so a human can confirm them.

Fuzzy never crosses countries: "Dinamo Zagreb" and "Dinamo Kiev" are near-identical strings.
"""

from __future__ import annotations

import csv
import re
import unicodedata
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from importlib import resources
from pathlib import Path

# Tokens that carry no identity: club-type prefixes/suffixes and filler words.
STOPWORDS = frozenset(
    """
    fc cf afc sc ssc ss as ac sk fk bc kv gnk nk pfc pfk jk sfp pae cd ud us uc rcd sv sbv
    club clube de del da do e di la le the
""".split()
)

# Letters NFKD doesn't decompose.
_TRANSLIT = str.maketrans(
    {
        "ø": "o",
        "Ø": "o",
        "ł": "l",
        "Ł": "l",
        "ß": "ss",
        "ı": "i",
        "đ": "d",
        "Đ": "d",
        "æ": "ae",
        "Æ": "ae",
        "œ": "oe",
    }
)

# football-data.org area codes are ISO 3166 alpha-3 (checked on the 2026-27 responses);
# openfootball uses FIFA-style codes. Map the ones that differ.
ISO_TO_FIFA = {
    "DEU": "GER",
    "NLD": "NED",
    "PRT": "POR",
    "CHE": "SUI",
    "HRV": "CRO",
    "DNK": "DEN",
    "GRC": "GRE",
    "BGR": "BUL",
    "SVN": "SVN",
}
# Countries treated as the same for matching. Monaco plays in the French league and
# openfootball lists it as both (FRA) and (MCO).
_SAME_COUNTRY = {"MCO": "FRA"}

FUZZY_MIN = 0.88  # similarity needed to accept a fuzzy match
FUZZY_MARGIN = 0.05  # ...and the runner-up must be at least this much worse


def normalize(name: str) -> str:
    """'Club Atlético de Madrid' -> 'atletico madrid'; 'FK Bodø/Glimt' -> 'bodo glimt'."""
    s = unicodedata.normalize("NFKD", name.translate(_TRANSLIT))
    s = "".join(c for c in s if not unicodedata.combining(c)).lower()
    s = re.sub(r"[^a-z0-9]+", " ", s)
    tokens = [t for t in s.split() if t not in STOPWORDS and not t.isdigit()]
    return " ".join(tokens) or s.strip()


def _is_word_prefix(a: list[str], b: list[str]) -> bool:
    short, long = (a, b) if len(a) <= len(b) else (b, a)
    return long[: len(short)] == short


def normalize_country(code: str | None) -> str | None:
    if not code:
        return None
    code = ISO_TO_FIFA.get(code.upper(), code.upper())
    return _SAME_COUNTRY.get(code, code)


def slugify(key: str) -> str:
    return key.replace(" ", "-")


@dataclass(frozen=True)
class Resolution:
    team_id: str
    method: str  # alias | exact | fuzzy | prefix | new
    score: float = 1.0
    matched_name: str | None = None  # for fuzzy: the known name it was matched to


@dataclass
class Team:
    team_id: str
    name: str  # display name
    country: str | None
    names: set[str] = field(default_factory=set)


class TeamRegistry:
    def __init__(self) -> None:
        self.teams: dict[str, Team] = {}
        self._by_key: dict[str, set[str]] = defaultdict(set)  # normalised name -> team ids
        self._alias: dict[str, set[str]] = defaultdict(set)  # curated aliases only

    # -- building -----------------------------------------------------------------------

    def add(self, team_id: str, name: str, country: str | None, curated: bool = False) -> None:
        team = self.teams.get(team_id)
        if team is None:
            team = self.teams[team_id] = Team(team_id, name, normalize_country(country))
        elif team.country is None:
            team.country = normalize_country(country)
        team.names.add(name)
        key = normalize(name)
        self._by_key[key].add(team_id)
        if curated:
            self._alias[key].add(team_id)

    @classmethod
    def from_alias_csv(cls, path: Path | None = None) -> TeamRegistry:
        """Load the curated table. The first row for each team_id sets its display name."""
        reg = cls()
        if path is None:
            text = (
                resources.files("ucl_forecaster")
                .joinpath("data/team_aliases.csv")
                .read_text(encoding="utf-8")
            )
        else:
            text = Path(path).read_text(encoding="utf-8")
        for row in csv.DictReader(
            line for line in text.splitlines() if line.strip() and not line.startswith("#")
        ):
            reg.add(row["team_id"], row["alias"], row["country"] or None, curated=True)
        return reg

    # -- lookup -------------------------------------------------------------------------

    def _pick(self, ids: set[str], country: str | None) -> str | None:
        if len(ids) == 1:
            return next(iter(ids))
        same = {i for i in ids if self.teams[i].country == country}
        return next(iter(same)) if len(same) == 1 else None

    def _country_ok(self, team: Team, country: str | None) -> bool:
        return country is None or team.country is None or team.country == country

    def resolve(self, name: str, country: str | None = None, register: bool = True) -> Resolution:
        country = normalize_country(country)
        key = normalize(name)

        for method, table in (("alias", self._alias), ("exact", self._by_key)):
            ids = {i for i in table.get(key, ()) if self._country_ok(self.teams[i], country)}
            if ids and (tid := self._pick(ids, country)):
                if register:
                    self.add(tid, name, country)
                return Resolution(tid, method)

        # Fuzzy, within the country.
        scored: list[tuple[float, str, str]] = []
        for other_key, ids in self._by_key.items():
            for tid in ids:
                if country is None or self.teams[tid].country != country:
                    continue
                scored.append((SequenceMatcher(None, key, other_key).ratio(), tid, other_key))
        scored.sort(reverse=True)
        if scored and scored[0][0] >= FUZZY_MIN:
            best, tid, other = scored[0]
            runner_up = next((s for s, t, _ in scored[1:] if t != tid), 0.0)
            if best - runner_up >= FUZZY_MARGIN:
                if register:
                    self.add(tid, name, country)
                return Resolution(tid, "fuzzy", round(best, 3), other)

        # Prefix: one name is the other plus trailing words ("AZ" / "AZ Alkmaar",
        # "Real Betis" / "Real Betis Balompié"). Leading words don't count: "Milan" is not
        # "Inter Milan" and "Barcelona" is not "Espanyol Barcelona". Within a country, and
        # only if there is a single candidate.
        if country is not None:
            words = key.split()
            hits = {
                (tid, k)
                for k, ids in self._by_key.items()
                for tid in ids
                if self.teams[tid].country == country
                and k != key
                and _is_word_prefix(words, k.split())
            }
            if len({tid for tid, _ in hits}) == 1:
                tid, other = next(iter(hits))
                if register:
                    self.add(tid, name, country)
                return Resolution(tid, "prefix", 0.0, other)

        tid = slugify(key)
        if tid in self.teams:  # same name, different country
            tid = f"{tid}-{(country or 'xx').lower()}"
        if register:
            self.add(tid, name, country)
        return Resolution(tid, "new")


@dataclass(frozen=True)
class NameMapRow:
    source: str
    raw_name: str
    country: str | None
    team_id: str
    method: str
    score: float
    matched_name: str | None


def build_name_map(
    registry: TeamRegistry, names: Iterable[tuple[str, str, str | None]]
) -> list[NameMapRow]:
    """Resolve every distinct (source, name, country). Feed newest data first so that
    current spellings become the display names."""
    seen: dict[tuple[str, str, str | None], NameMapRow] = {}
    for source, name, country in names:
        k = (source, name, country)
        if k in seen or name == "TBD":
            continue
        r = registry.resolve(name, country)
        seen[k] = NameMapRow(source, name, country, r.team_id, r.method, r.score, r.matched_name)
    return list(seen.values())
