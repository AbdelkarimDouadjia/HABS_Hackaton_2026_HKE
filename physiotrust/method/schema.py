"""Four-modality feature schema for the eye-free fork (replaces the raw-signal extractor's constants).

The EEG, ECG, EDA and respiration column lists are copied from research/h100/definitions.py and extract.py at
56bb131 (a test checks equality). No eye-tracking modality, feature, quality column or target exists here.
"""

ELECTRODES = "Fp1 Fp2 F3 F4 F7 F8 FC1 FC2 C3 C4 P3 P4 O1 O2 P7 P8".split()
E_COLS = [f"clean_{r}_{b}_{kind}" for r in range(3) for b in range(5) for kind in ("power", "relative", "change")]
E_COLS += [f"clean_channel_{c}_{b}" for c in ELECTRODES for b in (2, 3)]
G_COLS = ["eda_level", "eda_rise", "eda_peak", "eda_late_change", "eda_slope", "eda_std",
          "eda_positive_variation", "eda_negative_variation", "eda_residual_std", "eda_positive_count",
          "eda_negative_count", "eda_positive_prominence", "eda_negative_prominence", "eda_latency",
          "eda_shape_rise", "eda_shape_late", "eda_shape_residual", "eda_noise"]
ECG_COLS = ["heart_rate", "heart_rate_change", "rr_mad", "rr_range", "rr_successive_difference", "qrs_amplitude_cv"]
RESP_COLS = ["resp_log_amplitude", "resp_slope_relative", "resp_early_late", "resp_late_amp_ratio",
             "resp_velocity_relative", "resp_peak_proxy", "resp_spectral_proxy", "resp_concentration",
             "resp_cycle_cv", "resp_turning_fraction"]

RATINGS = ["rating_arousal", "rating_valence"]
MODALITIES = {
    "EEG": E_COLS + [f"baseline_delta_{r}_{band}" for r in range(3) for band in range(5)],
    "ECG": ECG_COLS, "EDA": G_COLS, "Respiration": RESP_COLS,
}
QUALITY = [f"q_{name}" for name in MODALITIES]
FEATURES = sum(MODALITIES.values(), [])
SESSION = ["participant_id", "day"]
