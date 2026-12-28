PYTHON ?= python3
CONFIG ?= configs/default.json

.PHONY: test smoke data study detector bench report reproduce

test:            ## unit, parity and detector tests; no data needed
	$(PYTHON) -W error::RuntimeWarning -m unittest discover -s tests -t .

smoke:           ## the whole study on synthetic events; no data needed
	$(PYTHON) -m leakfree.experiment --config configs/smoke.json

data/ml-1m/ratings.dat:
	mkdir -p data
	curl -L -o data/ml-1m.zip https://files.grouplens.org/datasets/movielens/ml-1m.zip
	unzip -o data/ml-1m.zip -d data

data: data/ml-1m/ratings.dat  ## download MovieLens-1M (about 6 MB; read its licence) and verify it
	cd data && shasum -a 256 -c ../data.sha256

study: data      ## one experiment: make study CONFIG=configs/example_label_delay.json
	$(PYTHON) -m leakfree.experiment --config $(CONFIG)

detector: data
	$(PYTHON) -m leakfree.validate

bench:
	$(PYTHON) -m leakfree.bench

report:          ## rewrite the tables in README.md and REPORT.md from results/
	$(PYTHON) -m leakfree.report

reproduce: data  ## everything in README.md and REPORT.md, from scratch
	$(MAKE) study CONFIG=configs/default.json
	$(MAKE) study CONFIG=configs/sensitivity_short_memory.json
	$(MAKE) detector bench report test
