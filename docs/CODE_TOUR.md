# Code tour

How to run the project in VS Code, and the order to read it in. The ideas sit in six files.

## Set up on a Mac (once)

1. Unzip the project and open the folder in VS Code (**File > Open Folder**). Install the Python extension when
   VS Code offers it.
2. Open a terminal in VS Code (**Terminal > New Terminal**) and run:

   ```bash
   python3 --version                                     # must be 3.12 or newer
   python3 -m venv .venv && source .venv/bin/activate
   make install
   ```

3. For a fresh forecast: `cp .env.example .env`, then paste your football-data.org key into `.env`. Git ignores that
   file, so the key stays on your Mac.
4. Download the data: `make data`.
5. Tell VS Code to use this Python: **Cmd+Shift+P > Python: Select Interpreter > .venv**.

## See it work

| Do this | You see |
| --- | --- |
| `make serve`, then open http://localhost:8000 | The report page with the saved forecast |
| `python walkthrough.py` | One match from raw results to a scored forecast, in eight steps |
| Press **F5** with a breakpoint set | The same, one line at a time, with every variable visible |
| `make simulate export` | A new forecast for today (needs the key) |
| `make backtest` | Every match model, scored on past seasons |
| `make seasons` | Title forecasts for 15 past seasons, against the real winners |
| `make test` | All the tests |

The first run of the walkthrough or a backtest rates every club before each past match day, which takes a few minutes. After that
it reads the result from `data/cache/`.

**Start with F5.** Open `walkthrough.py`, click left of the line `dc.fit(history, as_of=DATE)` to set a breakpoint,
press F5 and pick "Walkthrough". Hover over `history` or `grid` to look inside. F10 goes to the next line, F11 goes
into a function.

## Reading order

Paths are inside `src/ucl_forecaster/`.

| | File | Question it answers | Look for |
| --- | --- | --- | --- |
| 1 | `models.py`, `pipeline.py` | What is a match, and how does the data get here? | One record, whatever the source |
| 2 | `teams.py` | How do we know two names are one club? | `TeamRegistry.resolve` |
| 3 | `forecast/elo.py` | The simple rating | `_update`: expected against actual result |
| 4 | `forecast/dixon_coles.py` | How good is a club? | The docstring, then `neg_log_posterior` and `rates` |
| 5 | `forecast/recent.py` | Is it better than its rating lately? | `surprise` |
| 6 | `squads.py` | How strong is its squad on a given day? | `SquadTracker.advance` first, then `profile` |
| 7 | `forecast/adjusted.py` | What are form and squad worth? | `fit_weights`, then `rates` |
| 8 | `evidence.py`, `backtest.py` | How do we test without cheating? | `history = matches[date < day]`, and `past = date < day` |
| 9 | `tournament.py` | How does the Champions League work? | `rank_table`, `_Knockout.run`, `simulate` |
| 10 | `seasons.py`, `group_format.py` | Would it have picked past winners? | `_replay`, `score`, `analogs` |
| 11 | `simulation.py`, `current.py` | Who wins this season, and why? | `run`, `title_range`, `describe` |
| 12 | `validate.py`, `export.py`, `site/` | How does it stay correct and reach the page? | The rules, then JSON files in and charts out |

For the theory, read **Methods in detail** at the bottom of the report page next to files 4 to 11: its equations are
numbered, and its last table says which file does what.

Each file starts with a short explanation. The reasons behind the choices are in [DECISIONS.md](../DECISIONS.md).

## Try changing something

Predict the effect first. That is the quickest way to understand a model. Settings are in `config.yaml`.

- Set `features: [form]` and run `make simulate`. Which contender loses most without the squad part?
- Set `half_life_days: 365`. Old matches now fade fast. Who climbs? (The first run takes a few minutes.)
- Set `prior_sd: 0.01`. Form and squad now need far more evidence to count. What happens to Barcelona?

Keep a copy of `config.yaml`, `reports/` and `site/data/` first, or take them from the zip again to undo.

## Questions an interviewer will ask

1. **Who wins, and how sure are you?** Give the number and the range, then say that the favourite usually loses: one club
   against 35 others.
2. **How do you know nothing leaked from the future?** Every rating, form score and squad profile is built from events
   before the forecast day. Tests replace everything after that day with nonsense and check that nothing changes.
3. **Do squad values help?** They did on the seasons used for choosing and did not on the test. Results already say most of
   what value says. They stay in because of the rule set beforehand, and the report shows the forecast without them too.
4. **What went wrong?** At first the squad features were dropped after looking at the test seasons. That is choosing on the test.
   The rule was applied again on the choosing seasons only, and the mistake is written down in DECISIONS.md.
5. **How good is it really?** Clearly better than guessing over 15 seasons, and not proven better than plain ratings. Fifteen
   winners are too few to separate good models.
6. **Why simulate instead of calculating?** The title depends on 36 clubs, tie-breakers, a bracket and random draws at once.
