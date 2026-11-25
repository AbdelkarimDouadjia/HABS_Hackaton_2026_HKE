# Generated from research/h100/definitions.py at 56bb131de33c by physiotrust/tools/vendor_raw.py (eye-free raw fork).
# Do not edit by hand: change the generator and regenerate.
"""Audited Team 30 feature definitions used by the duration-aware extractor."""

import numpy as np

REGIONS = [set("Fp1 Fp2 AF3 AF4 F3 Fz F4 F7 F8".split()),
           set("FC1 FC2 C3 Cz C4 CP1 CP2".split()),
           set("P3 Pz P4 PO3 POz PO4 O1 Oz O2".split())]

CALIBRATION_V = np.array([-2.14, -1.99755, -1.59528, .0167, 1.70074, 2.00199])

CALIBRATION_KOHM = np.array([1000, 500, 250, 125, 50, 25])

def conductance(voltage_uv):
    return 1000 / np.interp(np.asarray(voltage_uv) / 1e6, CALIBRATION_V, CALIBRATION_KOHM)

BANDS = [(1, 4), (4, 8), (8, 13), (13, 30), (30, 40)]

ELECTRODES = "Fp1 Fp2 F3 F4 F7 F8 FC1 FC2 C3 C4 P3 P4 O1 O2 P7 P8".split()

E_COLS = [f"clean_{r}_{b}_{kind}" for r in range(3) for b in range(5)
          for kind in ("power", "relative", "change")]

E_COLS += [f"clean_channel_{c}_{b}" for c in ELECTRODES for b in (2, 3)]

G_COLS = ["eda_level", "eda_rise", "eda_peak", "eda_late_change", "eda_slope", "eda_std",
          "eda_positive_variation", "eda_negative_variation", "eda_residual_std", "eda_positive_count",
          "eda_negative_count", "eda_positive_prominence", "eda_negative_prominence", "eda_latency",
          "eda_shape_rise", "eda_shape_late", "eda_shape_residual", "eda_noise"]

ECG_COLS=['heart_rate','heart_rate_change','rr_mad','rr_range','rr_successive_difference','qrs_amplitude_cv']

RESP_COLS=['resp_log_amplitude','resp_slope_relative','resp_early_late','resp_late_amp_ratio',
           'resp_velocity_relative','resp_peak_proxy','resp_spectral_proxy','resp_concentration',
           'resp_cycle_cv','resp_turning_fraction']
