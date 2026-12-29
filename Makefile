# make all    everything, from download to report. Without a football-data.org key it uses past
#             seasons only and leaves the committed 2026-27 forecast as it is.
.PHONY: install data backtest seasons simulate export all update serve test lint

install:            ## exact versions from requirements.lock, plus this package
	pip install -r requirements.lock
	pip install --no-deps -e .

data:               ## download, match club names, validate
	ucl-data all

backtest:           ## score every match model on past seasons
	ucl-backtest

seasons:            ## title forecasts for 15 past seasons, scored against the real winners
	ucl-seasons

simulate:           ## this season: who wins it, how sure are we, and why
	ucl-simulate --skip-missing

export:             ## JSON files for the report page
	ucl-export

all: data backtest seasons simulate export

update: data simulate export   ## what the daily GitHub Action runs

serve:              ## open the report at http://localhost:8000
	python -m http.server 8000 --directory site

test:
	pytest

lint:
	ruff check .
	ruff format --check .
	mypy
