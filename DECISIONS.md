# Decisions

What was chosen, what else was possible, and why.

**Log loss** is the main score throughout: the average of -ln(probability given to what
happened). Lower is better. For a single match, guessing 1/3 each time scores 1.099. Being confident
and wrong costs the most, so it rewards honest probabilities rather than just picking winners.

## Foundations

| Decision | Alternatives | Why |
| --- | --- | --- |
| Goals are the 90-minute score | Final score including extra time | Extra time is 30 more minutes of tired football, and shootout kicks are not goals. Mixing them in would distort scoring rates. |
| One id per club; fuzzy matches only within a country and always written to a review file | Match on names alone | A wrong merge corrupts two clubs' ratings without any error showing. |
| Every model implements `fit(history, as_of)` and `predict_proba(fixtures)` | A script per model | Every model gets exactly the same data and test, so differences come from the models. |
| Walk-forward backtest: refit before each match day on earlier matches only | Random train/test split | A random split trains on next month to predict last month. Scores look better than they would be in real use. |
| Choose on 2016-17 to 2023-24, test on 2024-25 and 2025-26 | Choose on everything | Settings picked on the test seasons partly fit their luck. |
| Dixon-Coles with time decay and country shrinkage | Plain Poisson | Plain Poisson gets 0-0 and 1-1 slightly wrong, treats old matches like new ones, and overreacts to clubs with few European games. |

## One question: who wins the 2026/27 Champions League?

Version 1 (23 December 2026) compared five match models. On 28 December the project was refocused on
one question, and everything that did not help answer it was removed. The code is still in the git
history. What it taught us:

| Removed | What we learned from it |
| --- | --- |
| LightGBM on 15 features | Level with Dixon-Coles, not better. Its strongest inputs were Dixon-Coles forecasts. |
| Weighted ensemble of three models | No better than its best member. |
| League form score for seven leagues | Replaced by one that works in every competition and allows for the opponent. |
| Optuna and MLflow | Tools for searching many settings. The model has two left to choose. |
| Bookmaker benchmark | Closing odds beat every model here on league matches. Bookmakers know lineups. |
| Match-by-match live record | Replaced by a dated record of the title odds. |

The Elo and Dixon-Coles settings are the ones found by grid search in version 1.

## Data

### What each source can and cannot give

| Source | Used for | Gap |
| --- | --- | --- |
| openfootball | Champions League since 2011-12, seven leagues since 2019-20 | No complete league files before 2019-20 |
| football-data.org | 2026-27 results, fixtures and today's squads | No lineups; Slovan Bratislava's squad is missing |
| transfermarkt-datasets | League results 2012-13 to 2018-19, market values, minutes, lineups, transfers | Stopped updating in July 2026 |

**What follows from the gaps.** Market values are from June 2026. There are no 2026-27 lineups, so the
injury proxy and lineup stability can be tested on the past but not used today. For Slovan Bratislava
we use its last known squad. Lineups start in 2013-14, squads in 2012-13.

**Nothing from Transfermarkt is stored in this repository.** The dataset carries a CC0 licence, but
Transfermarkt collected the data and may see that differently. It is downloaded when needed. What
the repository does hold is our own output, such as ratings and squad totals per club.

### Joining clubs and players

Clubs were matched by their results: two clubs are the same if they have the same scores on the same
dates. That gave 249 clubs with no doubtful case. The rest were looked up by hand, and the whole list is
in `data/clubs.csv`. Today's players are matched on date of birth plus name, which works for 92% of
them. The missing ones are mostly young players without a market value, or from small leagues.

### Summer market values, for the past as well

The live forecast has values from June. Testing past seasons with January values would test a better
model than the one we run. So past seasons use values from before 1 July too. It cost nothing: the
newest values gave the same score.

## The match model

### Form is measured against expectation

Form is the average surprise in goal difference over the last ten matches in every competition: a 1-1
draw at a strong side counts for more than a narrow win over a weak one. **Alternative:** points
from the last five matches, which mostly says who had easy opponents.

### Squad features are added on top of the ratings

The model asks how much a better squad added *beyond* what Dixon-Coles expected. **Alternative:** put
squad value into the ratings directly. That makes it hard to see whether it helps, because results and
value mostly agree: the gap in value and the gap in expected goals have a correlation of 0.78.

### The match model uses form and squad features, chosen on 2016-17 to 2023-24 only

**Choice.** Dixon-Coles plus an adjustment for recent form, value of the best eleven, depth
(players 12 to 18) and Champions League knockout experience.

**The rule.** Take the variant with the lowest log loss on the choosing seasons, 2016-17 to
2023-24. Then score it once on 2024-25 and 2025-26, and report that score whatever it is.

**What the choosing seasons say** (1,000 matches, change in log loss, 95% bootstrap interval):

| comparison | change | interval |
|---|---|---|
| form v Dixon-Coles | -0.0026 | -0.0072 to +0.0021 |
| form + squad v Dixon-Coles | -0.0065 | -0.0124 to -0.0007 |
| form + squad v form | -0.0039 | -0.0078 to -0.0001 |

Leaving out each of the eight seasons in turn and choosing on the other seven gives form + squad
every time. About sixteen variants were compared, so these intervals are somewhat too optimistic.

**A mistake, and its correction.** We first dropped the squad features, because form alone scored
better on the test seasons (0.9169 against 0.9189). That was choosing on the test seasons, and it
also held squad to a stricter standard than form, whose own interval crosses zero. We went back to
the rule above. The result to quote for unseen seasons is **0.9189**, for the model that the
choosing seasons picked. The 0.9169 of form alone was looked at before a decision, so it is not
evidence for choosing form.

**What stays uncertain.** On the test seasons the squad features did not help: form + squad is
0.0035 better than Dixon-Coles, with an interval from 0.0132 better to 0.0069 worse. Value and
depth move together (correlation 0.95), so the sign of a single weight should not be read as "depth
is bad": only their sum means something.

**Alternatives.** Age made forecasts worse. The injury proxy and lineup stability gave no clear
gain, and there are no lineups for 2026-27 to compute them from. Market values from the summer and
the newest ones scored the same, so the summer ones are used: that is all the live forecast has.

## The tournament

### Tournament rules

- **Table ties**: points, goal difference, goals, away goals, wins, away wins, then opponents'
  points, goal difference and goals. UEFA goes on to disciplinary points and club coefficient. We
  don't have those, so a coin decides, which is rare that far down.
- **Bracket**: seeded by table place, with each open choice (such as whether 9th meets 23rd or
  24th) drawn at random until the real draw is known.
- **Ties**: two legs, no away-goals rule, the better-placed club at home second. Extra time is
  played at a third of the 90-minute scoring rate. Penalties are 50/50.
- **Taking over a seed**: a club that knocks out a better-placed one takes its place for later
  home-leg rights.

The code was not checked against the text of the 2026/27 regulations. It was checked against what
happened in 2024-25 and 2025-26: all 46 real ties are pairings the code allows, and the
better-placed club hosted the second leg in all 30 two-leg ties of 2025-26, counting seeds that were
taken over. (In 2024-25 the home order from the quarter-finals on was drawn instead.)

### Two kinds of uncertainty

Even with perfect ratings, results are random. But the ratings are not perfect either. Each
simulated season first draws a plausible set of ratings, then plays the matches with it.

The draws come from a *Laplace approximation*: near the best fit, treat the uncertainty as a bell
curve whose width depends on how quickly the fit gets worse as you move away. **Alternative:** a
bootstrap, refitting on resampled matches hundreds of times. It is slower and says much the same.

Using one draw per season keeps all 20,000 seasons independent, so the *Monte Carlo error* (how much
another run could differ) has a simple formula. It is at most 0.7 percentage points.

### The old format, for past seasons

Until 2023-24 there were eight groups of four. `group_format.py` plays that format, with
head-to-head tie-breakers, a draw that keeps apart clubs from one group or country, and away goals
until 2020-21. It leaves out the single-leg rounds of August 2020, which nobody could know about in
November 2019.

## Testing on past seasons

### Same point in the season, same information

Each past season is forecast from the day after matchday 5 of the old group stage or matchday 6 of the
league phase. Ratings, form, squads and weights use only what was known that day. Tests replace
everything after a date with nonsense and fail if any feature or forecast changes.

### Fifteen winners cannot choose a model

The settings were fixed before this test was first run. Only a bug in the Elo comparison for 2011-12
was fixed afterwards. The results
are in `reports/season_backtest.json`. In short: far better than guessing, and level with simpler
models within the uncertainty. On the seven seasons that played no part in choosing the match model,
plain Dixon-Coles was slightly ahead (2.37 against 2.39).

The model's favourite won once in 15 seasons, when about 3.5 were expected. That could be bad luck or a
real tendency to overrate favourites. With 15 seasons we can't tell, and correcting for it now would
be fitting to luck. The report shows the number instead.

### Similar past teams are context

They are the closest past teams on rating, squad value, knockout experience, form and points, each
measured against the field of its own season. They predict quarter-finalists worse than the simulator
does, so they don't change the odds. **Alternative:** blend them in, which would add noise.

### The range next to each title chance

The title chance already includes doubt about the ratings. The range shows how much of it there is: 200
plausible sets of ratings are drawn, each plays 1,000 seasons, and the middle 80% of the 200 title
chances is shown. It does not cover what the model cannot see, such as injuries.

## Running itself

*MLOps* is everything around a model that keeps it correct when nobody is watching: checked data,
repeatable installs, scheduled runs, and a record of how well it does.

### Validation stops the pipeline

`pandera` checks every match before a model sees it: no match twice, no impossible or half-missing
scores, dates inside the season, a known id for every club. If a rule breaks, the run stops, lists the
rows, and yesterday's forecasts stay online. **Alternative:** drop bad rows and carry on, which
hides the problem until the forecasts look odd.

Every club must also be in `clubs.csv`. A new spelling that slipped past the name matching
would create a "new" club with no history, so the first appearance of any club needs a person to
look at it.

### The odds over time can't be edited after the fact

Every daily run adds a dated row per club to `reports/title_history.csv`, and git records when. A
forecast saved on its own day is never replaced by one calculated later. The points before 28 December
2026 were calculated afterwards and are marked `replay`. They hide later results, but they use the squad
list of 28 December, because older lists were not saved.

### GitHub Actions on a daily schedule

One job each morning at 05:23 UTC, before the first kick-off: get results and squads, validate, refit,
simulate, save the dated forecast, commit, publish. **Alternatives:** Airflow or a small server. Both are
standard for many dependent jobs, but need hosting and upkeep that one daily job doesn't justify.

The API key is a GitHub Actions secret. Locally it lives in `.env`, which git ignores.

### `make all` works without a key

Someone cloning the repo has no API key. The pipeline then uses history only, reproduces both
backtests, and leaves the committed forecasts for this season alone.

### Pinned versions

`requirements.lock` lists the exact version of every package, so a run next year installs what
this one did. `pyproject.toml` keeps the loose limits. Refresh with
`uv pip compile pyproject.toml --extra dev --universal --python-version 3.12 -o requirements.lock`.

## The report page

It is a static page that reads JSON files, so there is nothing to host or keep running. The what-if
simulator runs in the visitor's browser, which means the simulator exists twice, in Python and in
JavaScript. A test plays 20,000 seasons in both and fails if they disagree. All results on the page are
read from those files, so they change when the model does.

The methods section at the bottom is written like a short paper: model equations, estimation, evaluation,
results, threats to validity and references. Its settings, weights and scores also come from the files.
Equations are MathML, which browsers draw themselves. **Alternative:** a library such as KaTeX or MathJax, one
more dependency for eight equations.
