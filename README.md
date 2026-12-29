# UCL Forecaster

**Who wins the 2026/27 Champions League, and how sure are we?**

On 28 December 2026 the model makes **Barcelona favourites at 23%**. That leaves a 77% chance that someone else wins it.

| Club | Title chance | Range | From results alone |
| --- | --- | --- | --- |
| Barcelona | **23%** | 16 to 30% | 12% |
| Real Madrid | 18% | 13 to 25% | 11% |
| PSG | 14% | 9 to 20% | 12% |
| Man City | 12% | 7 to 17% | 16% |
| Arsenal | 10% | 6 to 14% | 13% |
| Liverpool | 8% | 5 to 12% | 10% |

The range shows how far the chance moves when the ratings vary within what the data allows. The report page updates
every morning; this table is a snapshot.

![The report page: title odds, contenders, odds over time and the what-if simulator](docs/demo.gif)

## Run it

You need Python 3.12 or newer. From the project folder:

```bash
python3 -m venv .venv && source .venv/bin/activate
make install
make all serve     # data, tests on past seasons, forecast, then the report at http://localhost:8000
```

This downloads about 200 MB once and takes a few minutes. Without a key you get the past seasons and the saved forecast. For
a fresh forecast, copy `.env.example` to `.env` and paste a free [football-data.org](https://www.football-data.org) key.

New to the code? Start with [docs/CODE_TOUR.md](docs/CODE_TOUR.md) and `python walkthrough.py`.

## How it works

1. **Rate every club.** An attack and a defence rating from results since 2011, with old matches fading (Dixon-Coles).
2. **Adjust for form and squad.** Past Champions League matches show how much recent form, the value of the best eleven,
   depth and knockout experience were worth beyond the ratings.
3. **Play out the season 20,000 times**, with the real tie-breakers and bracket, and slightly different ratings each time.
4. **Count the winners.** Then show each contender's strengths, weaknesses and most similar past teams.

```mermaid
flowchart LR
  A[Results<br>since 2011] --> V{Validate}
  B[This season's<br>results and squads] --> V
  V -- fails --> X[Stop, keep<br>yesterday's forecast]
  V --> R[Ratings]
  T[Player values<br>and minutes] --> Q[Squad<br>profiles]
  R --> M[Match model]
  Q --> M
  M --> P[15 past seasons<br>replayed]
  M --> S[20,000 simulated<br>seasons]
  S --> W[Report page]
  P --> W
```

## How well did it do on past seasons?

For each of the last 15 seasons, the model went back to the same point in the season, saw only what was known that day, and
forecast the winner.

| 15 seasons | This model | Ratings only (Dixon-Coles) | Elo | Blind guess |
| --- | --- | --- | --- | --- |
| Log loss of the winner's chance, lower is better | **2.35** | 2.39 | 2.50 | 3.48 |
| The same, on the 7 seasons not used to choose the model | 2.39 | **2.37** | 2.43 | 3.50 |
| Winner was in its top 5 | 11 | 11 | 9 | |
| Its favourite won | 1 | 0 | 2 | |

- **It is far better than guessing.** The 95% range of the gain is 0.67 to 1.51.
- **It is not proven better than simpler ratings.** Fifteen winners are too few to tell.
- **A favourite is not a safe pick.** Its favourite won once, when about 3.5 wins were expected.

On single matches, the model was chosen on 2016 to 2024 and then scored on 378 matches it had not been chosen on, from 2024 to 2026:

| Model | Choosing seasons | Test seasons | Change on the test (95% range) |
| --- | --- | --- | --- |
| Elo | 0.9260 | 0.9530 | +0.031 (+0.004 to +0.057) |
| Ratings only | 0.9093 | 0.9223 | |
| Ratings + form | 0.9067 | 0.9169 | -0.005 (-0.015 to +0.004) |
| **Ratings + form + squad (used)** | **0.9028** | 0.9189 | -0.003 (-0.013 to +0.007) |

The squad features helped on the choosing seasons and not on the test. An early draft dropped them for that reason, which would
have been choosing on the test seasons, so we went back. [DECISIONS.md](DECISIONS.md) has the full story.

## Limitations

- **Injuries are missing.** An injury proxy was tested on past seasons, but free lineups for 2026/27 do not exist.
- **Transfers count only in part.** Squad lists update daily, but a signing changes the odds only through value and experience.
- **Market values are from June 2026,** because the open dataset stopped updating. They are a rough proxy for quality.
- **There are few past winners.** Fifteen seasons cannot prove a small improvement.
- **Domestic form covers seven leagues.** Other clubs are judged on Champions League matches only.
- UEFA's last tie-breakers are replaced by a random draw. The bracket was checked against 46 real ties, not the regulations.

## What is where

| Path | What is there |
| --- | --- |
| `src/ucl_forecaster/` | Data, squads, simulator, tests on past seasons, export |
| `src/ucl_forecaster/forecast/` | The match models |
| `site/` | The report page: plain HTML, CSS, JavaScript and D3 |
| `reports/` | Results, including every dated forecast in `title_history.csv` |
| `config.yaml` | Every setting, and which seasons are for choosing and testing |
| `.github/workflows/` | Checks on every push, and the daily update |

## Data

| Source | Used for | Terms |
| --- | --- | --- |
| [openfootball](https://github.com/openfootball) | Champions League since 2011/12, seven leagues since 2019/20 | Public domain (CC0) |
| [football-data.org](https://www.football-data.org) | This season's results, fixtures and squads | Free key |
| [transfermarkt-datasets](https://github.com/dcaribou/transfermarkt-datasets) | Market values, minutes, lineups, transfers, older league results | Dataset is CC0, collected from Transfermarkt. Downloaded when needed, never stored here |

