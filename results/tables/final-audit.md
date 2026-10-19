# Our verification and submission record

Updated 19 October 2026. We describe our hypothetical simulation and reproduction work here; we did not measure real model performance or hardware energy.

## What we verified

- We compared six strategies over five baseline days, giving 30 runs, and ran sixteen control/stress cases. We did not include Site-aware in the stress runs.
- We fitted predictors on 4,000 historical requests and validated them on 1,000 others, keeping each request's four outcomes together. We kept predictors and the checker fixed during evaluation.
- We counted every executed routing calculation, generation and response check. We kept hidden labels and unexecuted checking scores out of routing inputs.
- We audited all 46 saved runs. We also repeated the study from source without saved inputs: both fitted model files, 414 numerical files and eleven analysis CSVs matched. We used the same installed macOS environment for that comparison.
- We found a rounding problem in the equal-carbon control. We corrected it using a 1e-10 gCO2 tie tolerance, repeated the affected runs and removed obsolete outputs.

## Our report

We build `report/267391610.pdf` from `report/main.qmd`. Our current PDF has 25 pages. We keep the summary and memo to one page each, include a page number on the summary, omit editing labels and identifying author metadata, and inspect the rendered pages.

We use nominal 12-point body, caption and table text. Some figure labels remain smaller and need final submission review.

## What remains before submission

- We need public code access and the repository URL in the designated submission field for award consideration. Our working repository is currently private.
- We need to upload the clean PDF before the official deadline and retain confirmation. We have not verified a submission receipt.

We give reproduction commands in the root README and file provenance in the analysis/presentation manifests. Our audits and reproduction comparisons support internal consistency and repeatability under the stated assumptions. We do not treat them as empirical validation or certification of contest compliance.
