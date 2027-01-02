"""Run the study.

    python process.py --demo                      made-up data, under a minute
    python process.py --data DATASET              the HABS dataset (access on request)
    python process.py --figures                   redraw the paper's figures from results/

On the HABS platform the job calls process(data_dir, out_dir).
"""

import argparse
import json
from pathlib import Path

import numpy as np

from physiotrust import analysis, figures, signals

RESULTS = Path(__file__).parent / "results"


def summarise_response(around):
    """Average response around the start of a video, with a 95% interval over people."""
    weights = analysis.resample_people(len(around), seed=4)
    known = np.isfinite(around)
    average = np.einsum("rp,pst->rst", weights, np.nan_to_num(around)) / np.einsum("rp,pst->rst", weights, known)
    low, high = np.nanpercentile(average[1:], [2.5, 97.5], axis=0)
    return {signal: {"value": average[0, i].tolist(), "low": low[i].tolist(), "high": high[i].tolist()}
            for i, signal in enumerate(signals.SIGNALS)}


def report(results):
    new = results["new_person"]
    print(f"\n{results['sample']['people']} people, {results['sample']['clips']} clips")
    for part in ("levels", "reactions", "all"):
        d = new[part]["own clips, 5 clips"]
        print(f"  {part:<10} error after five clips: {d['value']:.1f}% lower than the average viewer "
              f"[{d['low']:.1f}, {d['high']:.1f}]")


def finish(clips, around, rest, out_dir):
    results = analysis.run_all(clips, rest)
    results["average_response"] = summarise_response(around)
    (out_dir / "results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    figures.draw_all(results, out_dir)
    report(results)
    print(f"  wrote results.json and three figures to {out_dir}")


def process(data_dir, out_dir, people=None):
    """Measure the recordings, run the tests and draw the figures.

    Without a list of people this takes everyone in the two campaigns, including
    the people we held out during the hackathon.
    """
    clips, around, rest = signals.measure_dataset(data_dir, people)
    clips.to_csv(out_dir / "clips.csv", index=False)      # individual data: keep private
    finish(clips, around, rest, out_dir)


def demo(out_dir):
    """The same analysis on made-up people, to check the installation."""
    clips, rest = analysis.simulate()
    size = clips.person.nunique(), len(signals.SIGNALS), 1
    time = np.linspace(-signals.BEFORE, signals.AFTER, (signals.BEFORE + signals.AFTER) * signals.CURVE_HZ)
    strength = np.random.default_rng(0).normal(-1, 1, size) * np.array([1, 2, 0.01, 0.1])[:, None]
    finish(clips, strength * np.maximum(time, 0) * np.exp(-np.maximum(time, 0) / 4) / 1.5, rest, out_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, help="folder that holds labels_train.csv and PREPROCESSED/")
    parser.add_argument("--out", type=Path, help="where to write the results (default: a folder in out/)")
    parser.add_argument("--people", type=Path, help="optional text file with the participant codes to use")
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--figures", action="store_true")
    options = parser.parse_args()
    if not (options.demo or options.figures or options.data):
        parser.exit(message=parser.format_help())
    if options.out is None:
        options.out = Path("out", "demo" if options.demo else "figures" if options.figures else "study")
    options.out.mkdir(parents=True, exist_ok=True)
    if options.figures:
        figures.draw_all(json.loads((RESULTS / "results.json").read_text(encoding="utf-8")), options.out)
        print(f"wrote three figures to {options.out}")
    elif options.demo:
        demo(options.out)
    else:
        process(options.data, options.out, options.people and options.people.read_text().split())
