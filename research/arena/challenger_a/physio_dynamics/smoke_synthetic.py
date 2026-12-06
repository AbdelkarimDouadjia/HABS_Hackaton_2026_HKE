"""Code-path smoke test of run_dynamics on the synthetic demonstration cohort (no real data, no outcome)."""
import numpy as np
import pandas as pd

import run_dynamics as D
from physiotrust import synthetic as S

if __name__ == "__main__":
    frame = S.cohort(n_people=40, seed=7).reset_index(drop=True)
    rng = np.random.default_rng(0)
    P = pd.DataFrame(rng.normal(size=(len(frame), len(D.PRE_X))), index=frame.index, columns=D.PRE_X)
    P.iloc[::7] = np.nan
    rows, coord, keys, info = D.outer_fold((0, frame, P, D.E.config()))
    assert rows and keys and len(coord) == len(rows)
    print("ok", len(rows), len(keys), info["A2"]["alpha"], info["A3_run"], info["cov"]["n_sessions"], info["seconds"])
