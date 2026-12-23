# The Switching Point · Carbon-aware AI routing

**🥈 Silver Medal · Undergraduate Division**  
2026 European Mathematical Contest in Modelling (EuroMCM) · Problem λ · Team 267391610

[Read the research paper](report/267391610.pdf) · [Explore the simulation](scripts/model.py) · [View the results](results/tables/policy_summary.csv)

Which AI model should answer a query? How much effort should it spend, which data centre should process it, and is it worth waiting for cleaner electricity?

We built a Python simulation to make all four decisions for each incoming request. We compared six routing strategies on the same 25,176 requests across five simulated days.

**Our recommendation was to choose a cleaner data centre before asking users to wait.** Compared with prioritising the earliest finish, choosing where to run each query cut simulated CO₂ emissions per request by **25.65%**. The share of acceptable answers delivered on time stayed near **96%**, while mean response time rose from **5.01 to 8.09 seconds**.

## What changed when we gave the router more choices?

| Strategy | Acceptable by deadline | Mean response time | Electricity per day | CO₂ per request |
| :--- | ---: | ---: | ---: | ---: |
| Fixed Alfa | 81.90% | 2.08 s | 0.280 kWh | 5.413 mg |
| Fixed Bravo | 91.36% | 6.10 s | 0.841 kWh | 18.497 mg |
| Mixture | 86.81% | 4.07 s | 0.557 kWh | 11.204 mg |
| Immediate | 95.95% | 5.01 s | 0.680 kWh | 14.079 mg |
| **Site-aware** | **95.92%** | **8.09 s** | **0.678 kWh** | **10.468 mg** |
| Flexible | 95.92% | 22.57 min | 0.679 kWh | 10.054 mg |

*Five-day simulation averages. We count every incoming request when measuring service and emissions. Response times cover returned answers. Percentage savings average the daily reductions.*

**Model and effort.** Always using Bravo at standard effort gave acceptable answers on time for 91.36% of requests. Immediate chose the model and effort for each query, checked the answer and could try again. Together, those changes raised the rate to 95.95% and cut emissions by 23.88%. Average response time improved, but the average daily 95th percentile rose from 8.79 to 14.89 seconds.

**Location.** Immediate kept the earliest finish for each model and effort choice. Site-aware also considered data centres that could finish a little later using cleaner electricity. Daily electricity use barely changed. The emissions saving came largely from the difference in how much CO₂ each grid emitted per unit of electricity.

**Timing.** Flexible could delay a job for up to two hours within its deadline. That saved a further 3.95% in emissions relative to Site-aware, but the average response took over 22 minutes. We would reserve this option for work that can wait.

![Site Y becomes cleaner than Site X around midday. The chart on the right shows how deliberate waiting adds substantial delay for a small further emissions reduction.](results/figures/placement-tradeoff.png)

## How the router makes a decision

1. **Estimate answer quality.** Four logistic regression models use task type, estimated difficulty and workload size to predict the chance of an acceptable answer for each combination of Alfa or Bravo and standard or additional effort.
2. **Find a feasible schedule.** A discrete-event simulation tracks busy servers across three data centres. The router rules out options that exceed the request’s deadline or computational budget.
3. **Choose the lowest-emission option** among those with at least an 85% predicted chance of success. If none reaches that target, the router favours the feasible choice most likely to succeed.
4. **Check the answer.** A separate predictor uses a simulated quality score to reassess the result. A failed check can trigger one more attempt. We count the electricity and time spent on routing, checking and both attempts.

### One query with a 30-second deadline

For a [recorded reasoning task](results/tables/worked-request.qmd), the router estimated that Alfa had a 64% chance of success at standard effort and 75% with extra effort. Bravo cleared the target at standard effort with an 87% chance.

The router chose Bravo at Site Y. The first answer failed its check, so the router switched to Site X and increased Bravo’s effort. The second answer passed and the simulation confirmed it was acceptable. The full request took **22.8 seconds** and used **0.626 Wh** of electricity, producing **73.0 mg of CO₂**.

## How we tested the strategy

We trained the predictors on 4,000 synthetic requests and validated them on 1,000 more. During evaluation, the router could see only information available at decision time. We kept the true simulated outcomes hidden until scoring.

We ran **30 baseline comparisons and 16 control and stress runs**. Harder tasks could reverse Immediate’s emissions advantage over Fixed Bravo. When all sites had the same carbon intensity, waiting offered no emissions benefit. We evaluated Site-aware only under baseline conditions.

The models, requests and electricity use were simulated. We counted active computation and excluded cooling, idle servers and networking. A deployment would need measured hardware costs, real task outcomes and local grid forecasts to test whether these savings hold.

[Assumptions and limitations](results/tables/claims-and-limitations.md) · [Stress test results](results/tables/stress-results.qmd) · [Verification record](results/tables/final-audit.md)

<details>
<summary><strong>Reproduce the study and rebuild the paper</strong></summary>

We used Python 3.14.0 on Apple silicon, Quarto 1.9.38 and XeLaTeX from TeX Live 2026. The simulation requires no paid API, GPU or external dataset.

From the repository root on macOS or Linux, run

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check

python scripts/run.py --profile final --fit-pre-answer
python scripts/run.py --profile final --fit-checker
python scripts/run.py --profile final --simulate-all
python scripts/audit.py results/runs/final/study
python scripts/analyse.py results/runs/final/study
python scripts/make_report.py
quarto render report/main.qmd --to pdf
```

To rebuild only the paper from the included tables and figures, run the final command. The full workflow regenerates the detailed logs and inputs excluded from Git.

| Project files | Purpose |
| --- | --- |
| [Configuration](config.json) and [data guide](data/README.md) | Assumptions, seeds, units and available inputs |
| [Model](scripts/model.py) and [experiment runner](scripts/run.py) | Prediction, scheduling and simulation |
| [Audit](scripts/audit.py) and [analysis](scripts/analyse.py) | Check costs and schedules, then compare strategies |
| [Report generator](scripts/make_report.py) and [Quarto source](report/main.qmd) | Produce figures, tables and the paper |

</details>
