"""From a raw recording to eight numbers per video clip.

Each signal is turned into one slow curve with four values per second. For a
clip, the *level* is the mean of that curve while the video plays, and the
*reaction* is the level minus the mean of the five seconds before it.
"""

import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyedflib
from scipy.ndimage import median_filter
from scipy.signal import butter, find_peaks, hilbert, sosfiltfilt

warnings.filterwarnings("ignore", "Mean of empty slice")     # a signal can be missing for a whole clip

SIGNALS = ["brain", "heart", "skin", "breathing"]
MEASURES = [f"{signal}_{part}" for part in ("level", "reaction") for signal in SIGNALS]

CAMPAIGNS = {"2", "4"}       # campaign 1 stays reserved; see docs/analysis_plan.md
CURVE_HZ = 4
BEFORE, AFTER = 5, 10        # seconds kept around the start of a clip
GET_READY = 2                # people start to respond about two seconds before the video
CLIP_SECONDS = (7, 12)
MIN_VALID = 0.8              # share of a window that must hold usable samples

POSTERIOR = {"P1", "P2", "P3", "P4", "Pz", "PO3", "PO4", "PO5", "PO6", "PO7", "PO8", "POz", "O1", "O2"}

# Skin conductance is stored as an amplifier voltage. This is the organisers'
# conversion table (volts to kiloohms).
GSR_VOLTS = [-2.14, -1.99755, -1.59528, 0.0167, 1.70074, 2.00199]
GSR_KOHMS = [1000, 500, 250, 125, 50, 25]


def bandpass(x, low, high, rate, order=3):
    return sosfiltfilt(butter(order, (low, high), "bandpass", fs=rate, output="sos"), x)


def block_mean(x, size):
    n = len(x) // size
    return x[: n * size].reshape(n, size).mean(axis=1)


def alpha_share(channels, rate):
    """Share of 1-40 Hz power that lies between 8 and 13 Hz, in decibels."""
    taper, shares = np.hanning(200).astype(np.float32), []
    for channel in channels:                        # one at a time, to keep memory low
        x = np.asarray(channel[::round(rate / 200)], dtype=np.float32)       # already low-passed at 48 Hz
        windows = np.lib.stride_tricks.sliding_window_view(x, 200)[:: 200 // CURVE_HZ]
        power = np.abs(np.fft.rfft(windows * taper, axis=1)) ** 2            # 1 Hz bins
        share = power[:, 8:14].sum(axis=1) / np.maximum(power[:, 1:41].sum(axis=1), 1e-12)
        swing = np.ptp(windows, axis=1)                                      # in microvolts
        share[(swing > 150) | (swing == 0)] = np.nan                         # movement artefact, or no signal
        shares.append(share)
    shares = np.stack(shares)
    usable = np.isfinite(shares).mean(axis=0) >= 0.5
    curve = np.full(shares.shape[1], np.nan)
    curve[usable] = 10 * np.log10(np.nanmean(shares[:, usable], axis=0))
    return np.concatenate([np.full(CURVE_HZ // 2, np.nan), curve])           # windows are centred


def heart_rate(ecg, rate):
    """Beats per minute, from the time between heartbeats."""
    x = block_mean(ecg, round(rate / 250))
    energy = np.convolve(bandpass(x, 5, 20, 250) ** 2, np.ones(25) / 25, "same")
    typical = median_filter(pd.Series(energy).rolling(250, center=True, min_periods=1).max().to_numpy()[::25], 81)
    typical = np.repeat(typical, 25)[: len(energy)]
    beats, _ = find_peaks(energy / np.maximum(typical, 1e-12), height=0.5, distance=80)
    gaps = np.diff(beats) / 250
    good = (gaps > 0.33) & (gaps < 1.8) & (np.abs(gaps / median_filter(gaps, 9) - 1) < 0.3)
    middles = (beats[:-1] + beats[1:]) / 2 / 250
    times = np.arange(int(len(x) / 250 * CURVE_HZ)) / CURVE_HZ
    if good.sum() < 10:
        return np.full(len(times), np.nan)
    curve = np.interp(times, middles[good], 60 / gaps[good], left=np.nan, right=np.nan)
    nearest = np.abs(times[:, None] - middles[good][np.clip(
        np.searchsorted(middles[good], times)[:, None] + [-1, 0], 0, good.sum() - 1)]).min(axis=1)
    curve[nearest > 2] = np.nan                    # no reliable heartbeat close by
    return curve


def skin_conductance(voltage_uv, rate):
    """Natural log of skin conductance in microsiemens."""
    volts = block_mean(voltage_uv, round(rate / CURVE_HZ)) / 1e6
    curve = np.log(1000 / np.interp(volts, GSR_VOLTS, GSR_KOHMS))
    curve[(volts <= GSR_VOLTS[0]) | (volts >= GSR_VOLTS[-1])] = np.nan       # electrode off the scale
    return curve


def breathing_depth(belt, rate):
    """Natural log of the size of the breathing movement (belt units)."""
    x = block_mean(belt, round(rate / 20))
    envelope = np.abs(hilbert(bandpass(x - x.mean(), 0.1, 0.5, 20, order=2)))
    movement = pd.Series(x).rolling(100, center=True, min_periods=50).std().to_numpy()
    envelope[movement <= max(0.02 * np.median(movement), 1e-6)] = np.nan     # belt not moving
    return np.log(np.maximum(envelope, 1e-6))[:: 20 // CURVE_HZ]


def read_curves(bdf):
    """Return the four curves of one recording and its event markers."""
    with pyedflib.EdfReader(str(bdf)) as file:
        index = {label: i for i, label in enumerate(file.getSignalLabels())}
        rate = file.getSampleFrequency(index["Pz"])
        eeg = (file.readSignal(index[name]) for name in sorted(POSTERIOR & index.keys()))
        curves = {
            "brain": alpha_share(eeg, rate),
            "heart": heart_rate(file.readSignal(index["ECG"]), rate),
            "skin": skin_conductance(file.readSignal(index["GSR"]), rate),
            "breathing": breathing_depth(file.readSignal(index["Resp"]), rate),
        }
        onsets, _, codes = file.readAnnotations()
    length = min(map(len, curves.values()))
    return np.stack([curves[s][:length] for s in SIGNALS]), list(zip(onsets, codes))


def window_mean(curves, start, stop):
    part = curves[:, round(start * CURVE_HZ): round(stop * CURVE_HZ)]
    enough = np.isfinite(part).mean(axis=1) >= MIN_VALID
    means = np.full(len(curves), np.nan)
    means[enough] = np.nanmean(part[enough], axis=1)
    return means


def measure_recording(bdf, trials):
    """One row per usable clip, the average curve around clip onset, and the resting level.

    Returns None if the recording holds no usable clip.
    """
    curves, events = read_curves(bdf)
    ends = dict(zip(trials.start_marker.astype(int), trials.end_marker.astype(int)))
    info = trials.set_index(trials.start_marker.astype(int))
    previous = [0.0] + [time for time, _ in events]     # the last marker of any kind before each event
    clips = [(start, stop, int(code), start - before)
             for (start, code), (stop, next_code), before in zip(events, events[1:], previous)
             if code.isdigit() and next_code.isdigit() and ends.get(int(code)) == int(next_code)]

    rows, around = [], []
    for position, (start, stop, code, pause) in enumerate(clips, 1):
        if not (CLIP_SECONDS[0] <= stop - start <= CLIP_SECONDS[1] and pause >= BEFORE):
            continue
        level = window_mean(curves, start, stop)
        reaction = level - window_mean(curves, start - BEFORE, start)
        early = window_mean(curves, start - BEFORE, start - GET_READY)     # for a robustness check
        trial = info.loc[code]
        rows.append({"person": trial.participant_id, "campaign": trial.cohort, "video": trial.video,
                     "position": position, "arousal": float(trial.rating_arousal),
                     "valence": float(trial.rating_valence), **dict(zip(MEASURES, [*level, *reaction])),
                     **{f"{s}_early": v for s, v in zip(SIGNALS, early)}})
        first = round(start * CURVE_HZ)
        piece = curves[:, first - BEFORE * CURVE_HZ: first + AFTER * CURVE_HZ]
        if piece.shape[1] == (BEFORE + AFTER) * CURVE_HZ:
            around.append(piece - window_mean(curves, start - BEFORE, start)[:, None])
    if not around:
        return None

    rest = bdf.with_name(bdf.name.replace("emotion-video", "resting-state"))
    resting = dict.fromkeys(SIGNALS, np.nan)
    if rest.exists():
        rest_curves, _ = read_curves(rest)
        resting = dict(zip(SIGNALS, window_mean(rest_curves, 0, rest_curves.shape[1] / CURVE_HZ)))
    return pd.DataFrame(rows), np.nanmean(around, axis=0), {"person": bdf.parent.name, **resting}


def measure_dataset(data_dir, people=None, workers=2):
    """Measure the first-session recordings found under the dataset root.

    `people` is an optional list of participant codes. Codes that appear in more
    than one campaign, or whose labels are masked by the organisers, are left out.
    """
    labels = pd.read_csv(Path(data_dir) / "labels_train.csv", dtype=str, encoding="utf-8-sig")
    masked = labels[["cohort", "rating_arousal", "rating_valence"]].eq("TESTSUBJECT").any(axis=1)
    unclear = labels.groupby("participant_id").cohort.transform("nunique").ne(1)
    dropped = set(labels.participant_id[masked | unclear])
    labels = labels[labels.cohort.isin(CAMPAIGNS) & (labels.day.astype(float) == 1)]
    jobs = []
    for person, trials in labels.groupby("participant_id"):
        if person in dropped or (people is not None and person not in people):
            continue
        bdf = Path(data_dir) / "PREPROCESSED" / person / f"{person}_day-1_task-emotion-video_multimodal.bdf"
        if bdf.exists():
            jobs.append((bdf, trials))
    if not jobs:
        raise SystemExit(f"no matching first-session recording in {Path(data_dir) / 'PREPROCESSED'}")
    print(f"measuring {len(jobs)} recordings (the paper used 100)")
    with ProcessPoolExecutor(workers) as pool:
        results = list(pool.map(measure_recording, *zip(*jobs)))
    if None in results:
        print(f"left out {results.count(None)} recordings without a usable clip")
    results = [r for r in results if r is not None]
    clips = pd.concat([rows for rows, _, _ in results], ignore_index=True)
    about = pd.DataFrame([rest for _, _, rest in results])
    participants = pd.read_csv(Path(data_dir) / "participants_train.csv", encoding="utf-8-sig")
    about = about.merge(participants[["participant_id", "age", "gender"]].drop_duplicates("participant_id"),
                        left_on="person", right_on="participant_id", how="left")
    about["age"] = pd.to_numeric(about.age, errors="coerce")                 # some ages are masked with text
    return clips, np.stack([curve for _, curve, _ in results]), about
