# Simulation verification and reproducibility

We checked the simulation for internal consistency and repeated the study from source. All results describe hypothetical workloads and assumed hardware costs.

- We compared six strategies over five baseline days, giving 30 runs, and ran sixteen control/stress cases. We did not include Site-aware in the stress runs.
- We fitted predictors on 4,000 historical requests and validated them on 1,000 others, keeping each request's four outcomes together. We kept predictors and the checker fixed during evaluation.
- We counted every executed routing calculation, generation and response check. We kept hidden labels and unexecuted checking scores out of routing inputs.
- We audited all 46 saved runs. We also repeated the study from source without saved inputs: both fitted model files, 414 numerical files and eleven analysis CSVs matched. We used the same installed macOS environment for that comparison.
- We found a rounding problem in the equal-carbon control. We corrected it using a 1e-10 gCO2 tie tolerance, repeated the affected runs and removed obsolete outputs.

## Scope

The reproduction used the same software environment. It does not establish how commercial models or hardware would perform. See the [reproduction instructions](../../README.md), [analysis manifest](analysis-manifest.json) and [presentation manifest](presentation-manifest.json).
