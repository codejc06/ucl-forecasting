"""Build the clean match table the model trains on.

    ucl-data history   # openfootball: UCL 2011-12..2025-26 + leagues since 2019-20 (no key needed)
                       # transfermarkt-datasets: the same leagues 2012-13..2018-19
    ucl-data current   # football-data.org: 2026-27 UCL + domestic (needs FOOTBALL_DATA_API_KEY)
    ucl-data teams     # give every club one id; writes the review list
    ucl-data validate  # check matches.csv, and stop with an error if anything is wrong
    ucl-data all       # everything above, in order (without a key, `current` is skipped)

Outputs in data/processed/:
    matches_history.csv   matches_current.csv   matches.csv (both, with team ids)
    teams.csv             team_names.csv (every spelling -> id)
    team_review.csv       fuzzy matches and current-season clubs with no history: check these
"""

from __future__ import annotations

import argparse
import csv
import logging
from collections.abc import Iterable
from pathlib import Path

from .config import Settings, load_settings
from .models import Match
from .sources import football_data as fd
from .sources import openfootball as of
from .sources import transfermarkt as tm
from .teams import TeamRegistry, build_name_map
from .validate import validate_file

log = logging.getLogger("ucl_forecaster")

DOMESTIC_HISTORY_SEASONS = [f"{y}-{(y + 1) % 100:02d}" for y in range(2019, 2026)]
TRANSFERMARKT_SEASONS = (2012, 2018)  # first and last season, by starting year
CURRENT_SEASON = 2026
# Domestic leagues from football-data.org, with the country their clubs are in.
FD_DOMESTIC = {
    "PL": "ENG",
    "PD": "ESP",
    "BL1": "GER",
    "SA": "ITA",
    "FL1": "FRA",
    "PPL": "POR",
    "DED": "NED",
}


def write_matches(path: Path, matches: Iterable[Match]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=Match.columns())
        w.writeheader()
        for m in matches:
            w.writerow(m.to_row())
            n += 1
    return n


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def run_history(s: Settings, refresh: bool = False) -> Path:
    ucl = list(of.load_ucl(s.raw_dir, refresh=refresh))
    dom = list(of.load_domestic(s.raw_dir, DOMESTIC_HISTORY_SEASONS, refresh=refresh))
    # openfootball has no complete set of these leagues before 2019-20.
    games = tm.load_table("games", s.cache_dir, refresh=refresh)
    dom += tm.domestic_matches(games, *TRANSFERMARKT_SEASONS)
    out = s.processed_dir / "matches_history.csv"
    n = write_matches(out, sorted(ucl + dom, key=lambda m: (m.date, m.competition)))
    log.info("history: %d UCL + %d domestic matches -> %s (%d rows)", len(ucl), len(dom), out, n)
    return out


def write_squads(path: Path, payload: dict) -> None:
    """The registered players of every club today: name and date of birth."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["club", "country", "player", "born"])
        for t in payload.get("teams", []):
            country = fd.normalize_country((t.get("area") or {}).get("code"))
            for p in t.get("squad", []):
                w.writerow([t["name"], country or "", p["name"], p.get("dateOfBirth") or ""])


def run_current(s: Settings, season: int = CURRENT_SEASON, domestic: bool = True) -> Path:
    client = fd.FootballDataClient(
        s.require_api_key(),
        cache_dir=s.cache_dir,
        calls_per_minute=s.football_data_calls_per_minute,
    )
    clubs = client.teams("CL", season)
    countries = fd.team_countries(clubs)
    write_squads(s.processed_dir / "squads_current.csv", clubs)
    matches = fd.parse_matches(client.matches("CL", season), countries, season)
    if domestic:
        for code, country in FD_DOMESTIC.items():
            payload = client.matches(code, season)
            league = fd.parse_matches(payload, season=season)
            matches += [
                m.__class__(**{**m.__dict__, "home_country": country, "away_country": country})
                for m in league
            ]
    out = s.processed_dir / "matches_current.csv"
    write_matches(out, sorted(matches, key=lambda m: (m.date, m.competition)))
    played = sum(m.played for m in matches)
    log.info("current: %d matches (%d played) -> %s", len(matches), played, out)
    return out


def run_teams(s: Settings, alias_csv: Path | None = None) -> Path:
    files = [
        p
        for p in (s.processed_dir / "matches_current.csv", s.processed_dir / "matches_history.csv")
        if p.exists()
    ]
    if not files:
        raise SystemExit("no match files yet: run `ucl-data history` first")
    rows = [r for p in files for r in read_rows(p)]
    # Newest first so current spellings become display names; UCL before domestic so
    # countries come from the UCL files.
    rows.sort(key=lambda r: (r["date"], r["competition"] == "UCL"), reverse=True)

    reg = TeamRegistry.from_alias_csv(alias_csv)
    names = [
        (r["source"], r[f"{side}_team"], r[f"{side}_country"] or None)
        for r in rows
        if r["source"] != "transfermarkt"  # its teams are already our ids
        for side in ("home", "away")
    ]
    name_map = build_name_map(reg, names)
    lookup = {(n.source, n.raw_name, n.country): n.team_id for n in name_map}

    out = s.processed_dir
    with (out / "team_names.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["source", "raw_name", "country", "team_id", "method", "score", "matched_name"])
        for n in sorted(name_map, key=lambda n: (n.team_id, n.source, n.raw_name)):
            w.writerow(
                [
                    n.source,
                    n.raw_name,
                    n.country or "",
                    n.team_id,
                    n.method,
                    n.score,
                    n.matched_name or "",
                ]
            )

    def club(r: dict[str, str], side: str) -> str:
        if r["source"] == "transfermarkt":
            return r[f"{side}_team"]
        return lookup.get((r["source"], r[f"{side}_team"], r[f"{side}_country"] or None), "")

    used = {n.team_id for n in name_map}
    with (out / "teams.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["team_id", "name", "country", "n_spellings"])
        for t in sorted((reg.teams[i] for i in used), key=lambda t: t.team_id):
            w.writerow([t.team_id, t.name, t.country or "", len(t.names)])

    # Clubs in this season's UCL that have no earlier match are either genuinely new or a
    # missed match. Both need a look, along with every fuzzy match.
    history_ids = {
        club(r, side)
        for r in rows
        if r["season"] < f"{CURRENT_SEASON}-"
        for side in ("home", "away")
        if r[f"{side}_team"] != "TBD"
    }
    review = [n for n in name_map if n.method in ("fuzzy", "prefix")]
    review += [
        n
        for n in name_map
        if n.source == "football-data" and n.method == "new" and n.team_id not in history_ids
    ]
    with (out / "team_review.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["reason", "source", "raw_name", "country", "team_id", "score", "matched_name"])
        for n in review:
            reason = {"fuzzy": "fuzzy match", "prefix": "prefix match"}.get(
                n.method, "no history found"
            )
            w.writerow(
                [
                    reason,
                    n.source,
                    n.raw_name,
                    n.country or "",
                    n.team_id,
                    n.score,
                    n.matched_name or "",
                ]
            )

    # One combined table with ids.
    combined = out / "matches.csv"
    with combined.open("w", newline="", encoding="utf-8") as f:
        table = csv.DictWriter(f, fieldnames=["home_id", "away_id", *Match.columns()])
        table.writeheader()
        for r in sorted(rows, key=lambda r: (r["date"], r["competition"])):
            r = dict(r)
            for side in ("home", "away"):
                r[f"{side}_id"] = club(r, side)
            table.writerow(r)

    log.info(
        "teams: %d spellings -> %d clubs; %d to review in %s",
        len(name_map),
        len(used),
        len(review),
        out / "team_review.csv",
    )
    return combined


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(
        prog="ucl-data", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("step", choices=["history", "current", "teams", "validate", "all"])
    p.add_argument("--refresh", action="store_true", help="re-download openfootball files")
    p.add_argument(
        "--no-domestic",
        action="store_true",
        help="current: fetch only the Champions League (1-2 API calls)",
    )
    p.add_argument("-v", "--verbose", action="store_true")
    a = p.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if a.verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )
    s = load_settings()
    if a.step in ("history", "all"):
        run_history(s, refresh=a.refresh)
    if a.step == "all" and not s.football_data_api_key:
        log.warning("no FOOTBALL_DATA_API_KEY: skipping the current season, history only")
    elif a.step in ("current", "all"):
        run_current(s, domestic=not a.no_domestic)
    if a.step in ("teams", "all"):
        run_teams(s)
    if a.step in ("validate", "all"):
        n = validate_file(s.processed_dir / "matches.csv")
        log.info("validation passed: %d matches", n)


if __name__ == "__main__":
    main()
