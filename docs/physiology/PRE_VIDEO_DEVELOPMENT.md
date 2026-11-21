# Pre-video development experiments

The principal result is the separately reserved C1 comparison of full versus frozen adaptive correction, conditional on post-video ratings and same-window recording quality. The following supporting studies use an assigned playlist and earlier observed measurements. Their query predictors exclude later ratings, quality and actual duration. They use strict complete-observation grids, no replacement for missing calibration slots, and a common fallback when none of the assigned early slots can be used.

| Development study | Matched later queries | Normalized MAE, common to full | Paired gain and 95% crossed recorded-ID and clip interval |
| --- | ---: | --- | --- |
| C1 P0 held development IDs | 298 across 8 IDs | 0.582668 to 0.530684 | +0.051984 [0.025055, 0.080069] |
| Frozen C1 P0 to C2 with early C2 support | 839 across 24 IDs | 0.660091 to 0.604786 | +0.055305 [0.038569, 0.075868] |

C1 uses the first five assigned early slots. The C2 transfer involves 87 complete earlier observations from 22 C2 IDs. The C1 encoder, coefficients, hyperparameters and training-derived target scales are frozen in the transfer. C2 query outcomes determine scoring and strict eligibility only. The separate secondary C2 common reference is held-ID cross-fitted. Absolute scores from the two studies remain in their protocol-specific comparisons. Both studies show more consistent value for levels, and neither established additional adaptive improvement over full calibration. Only 19 C2 query rows used clips absent from C1 training. Cross-cohort identity aliases could not be verified.

These development estimates describe the tested protocols and do not add an independent confirmation. The packaged CLI reproduces the reserved conditional C1 result. The pre-video experiments use separate, previously exposed feature archives.

[Paper and methods](SCIENTIFIC_PAPER_FINAL_REVIEW.pdf) · [Reserved result reproduction](REPRODUCTION_CLI.md)