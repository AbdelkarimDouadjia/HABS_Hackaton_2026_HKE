"""Code-path smoke test of median_diag on the synthetic demonstration cohort (no real data, no outcome)."""
import numpy as np
import pandas as pd

import median_diag as M
from physiotrust import synthetic as S

if __name__ == "__main__":
    frame = S.cohort(n_people=40, seed=7).reset_index(drop=True)
    for m in ("EEG", "ECG", "EDA", "Respiration"):
        if f"q_{m}" not in frame:
            frame[f"q_{m}"] = 1.0
    frame.loc[frame.index[::9], "q_EEG"] = 0.5
    rng = np.random.default_rng(0)
    P = pd.DataFrame(rng.normal(size=(len(frame), len(M.D.PRE_X))), index=frame.index, columns=M.D.PRE_X)
    P.iloc[::5] = np.nan
    rows, coord, choices, miss, alt, tot, secs = M.outer((0, frame, P, M.E.config()))
    assert rows and max(miss) < 1e-12, miss
    print("ok", len(rows), choices[0], alt, tot, secs)
