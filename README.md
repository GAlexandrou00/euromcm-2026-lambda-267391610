# EuroMCM 2026: The Switching Point

We are team **267391610**. We study Problem λ using a hypothetical simulation of model/effort selection, response checking, second attempts, and processing location and timing. We compare six strategies across five baseline days and sixteen control/stress runs. We did not collect real model responses, agency requests or hardware energy measurements. You can reproduce our study without a paid API, GPU or external dataset.

We keep the paper, summary and recommendation memo in [report/main.qmd](report/main.qmd). We build [report/267391610.pdf](report/267391610.pdf) from that source. We record our reproduction results in [the audit record](results/tables/final-audit.md).

## Files

| File | How we use it |
|---|---|
| [config.json](config.json) | Assumed parameters, random seeds and experiment settings |
| [scripts/model.py](scripts/model.py) | Request generation, predictors, routing, server scheduling and cost calculations |
| [scripts/run.py](scripts/run.py) | Fits the predictors, runs experiments and saves results |
| [scripts/audit.py](scripts/audit.py) | Checks saved costs, server schedules and outcomes |
| [scripts/analyse.py](scripts/analyse.py) | Summarises results and compares strategies |
| [scripts/make_report.py](scripts/make_report.py) | Creates figures, tables and headline values for the report |
| [data/README.md](data/README.md) | Data fields, units and information available to the router |
| [results/README.md](results/README.md) | Where results are saved and how they are generated |

## Environment

We ran the project on our computer using Python **3.14.0** on macOS with Apple silicon. We list our package versions in [requirements.txt](requirements.txt). We build the PDF with Quarto **1.9.38** and XeLaTeX from TeX Live 2026.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
```

We use `.venv/bin/python` to run the installed environment directly. If you use Windows, activate it with `.venv\Scripts\Activate.ps1` in PowerShell or `.venv\Scripts\activate.bat` in Command Prompt. We exclude environments and caches from Git so you can create your own.

## Complete reproduction

We use the following commands from the repository root after activating the environment:

```bash
python scripts/run.py --profile final --fit-pre-answer
python scripts/run.py --profile final --fit-checker
python scripts/run.py --profile final --simulate-all
python scripts/audit.py results/runs/final/study
python scripts/analyse.py results/runs/final/study
python scripts/make_report.py
quarto render report/main.qmd --to pdf
```

We run all 46 experiments with `--simulate-all`, keeping the fitted predictors fixed. We save the inputs, settings, models, source copies, logs and results. We give strategies the same requests and potential outcomes, and use hidden labels only to evaluate responses afterwards. We record Python runtime separately from the response times assumed in the simulation.

We originally saved 30 baseline runs in `results/runs/final/main` and sixteen control/stress runs in `results/runs/final/stress`. To reuse those outputs, we audit each collection and pass both to `scripts/analyse.py`. The commands above instead reproduce the same 46 runs in one `study` collection. We do not combine duplicate copies.

We share generated inputs across strategies within each scenario and seed. We use seeds 20261016–20261020 for the baseline and seed 20261016 for the control/stress illustrations. We report daily ranges rather than confidence intervals. We count work from failed searches, response checks and second attempts, and calculate service rates over all arriving requests.

We exclude detailed logs and input caches from Git because our commands regenerate them. We include `results/tables/` and `results/figures/` so you can build the report immediately. We use a tolerance of 1e-10 gCO2 when comparing emissions, which avoids rounding differences in the equal-carbon control.

## Development and diagnostics

```bash
python scripts/run.py --generate-data
python scripts/run.py --fit-pre-answer
python scripts/run.py --fit-checker
python scripts/run.py --simulate-all --output-dir results/runs/development/placement
python scripts/audit.py results/runs/development/placement
```

We use the smaller development profile, with 100 historical requests and 20 expected daily arrivals, when inspecting the implementation. We use the final profile for the reported findings. `--generate-data` saves inputs without fitting/routing. `--simulate-fixed` runs only the three unchecked fixed policies; `--simulate-immediate` adds immediate adaptive execution. `--preview-initial-routing` saves independent empty-calendar decisions, not a shared schedule or performance experiment.

We use `--scenario`, `--policy` and `--seed` to select planned experiments. We use `--output-dir`, `--pre-answer-models` and `--checker-model` to choose file locations. To inspect settings without running an experiment, we use `--print-config` or `--save-config PATH`. You can see all options with `python scripts/run.py --help`.

When we change assumptions or model logic, we rerun the affected experiments, audits, analysis and figures. For wording changes, we only rebuild the PDF. We retain the code, settings, seeds, fitted coefficients and package versions needed to reproduce the study.

## Reproduction

We repeated the study from a copy containing the source files but no saved inputs. The two fitted models, 414 numerical result files and eleven analysis CSVs matched the original outputs. This used the same installed Python environment. Details are in the [audit record](results/tables/final-audit.md). Running `python scripts/run.py` without a mode only loads the settings; use the commands above to run the experiments.

We include the report source, PDF and compact results, and exclude the regenerable run logs and Python environment.


## Editing the project

We edit report wording and references in `report/main.qmd`, model logic in `scripts/model.py`, and assumptions in `config.json`. We generate figures and tables through `scripts/make_report.py` after updating any affected results.

## Report build details

We keep the report configuration, headers and bibliography inside `report/main.qmd`. We use `table-layout.lua` to format tables. We build the PDF from saved outputs without repeating the simulation.

We treat emissions within 1e-10 gCO2 of the minimum as ties. Among qualified choices, we resolve ties by checked completion, declared model/effort and site order, server ID and start time. Below the quality target, we resolve equal highest predictions by completion time, then emissions and the same ordering. We retain earliest completion for below-target choices in carbon-aware modes. We implement these rules in `scripts/model.py` and `config.json`.

We process simultaneous events in this order: generation completions, carbon/availability observations, response returns and check completions, routing completions, redispatches and arrivals, then generation starts. We resolve remaining ties by original arrival, request ID and insertion order. We reserve actual generation durations without rounding to carbon intervals. For Flexible, we also consider free intervals at future 15-minute boundaries, remove duplicate choices, and enforce the two-hour start horizon and original deadline. We select for one request at a time.

We calculate the additional-energy limits from `emissions_per_arrival_gco2_difference` in `results/tables/paired_summary.csv`. We negate the five-day mean difference and multiply by 3,600,000/100 to obtain joules at Site X. We obtain 129.988 J for Site-aware over Immediate and 14.895 J for Flexible over Site-aware, rounded to 130 J and 15 J in the paper. We interpret these as break-even allowances beyond the costs already counted, not measured overheads.
