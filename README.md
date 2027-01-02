<p align="center"><img src="assets/logo.svg" alt="PhysioTrust" width="180"></p>

<h1 align="center">PhysioTrust</h1>
<p align="center"><b>Same video, same feelings, different bodies</b><br>
Team 30, HABS Neuro-AI Hackathon 2026</p>

**Question.** When two people watch the same short video and report the same feelings, do their bodies respond alike? If not, how many clips does a model need to learn a new person?

**Short answer.** Hardly. Two people who share the video and the feelings have signal levels as different as two strangers watching different videos, and reactions that are at most slightly closer. Five ten-second clips from a new person cut the prediction error on levels by nearly half, and a single clip already gives most of that. They barely help to predict how the person reacts to a video.

Read the [paper](paper/PhysioTrust_Paper.pdf) (4 pages), the [slides](slides/PhysioTrust_Slides.pptx) or the [analysis plan](docs/analysis_plan.md).

## Results

100 people, 4,851 clips, four signals: alpha waves (EEG), heart rate, skin conductance and breathing. For each signal we look at its **level** during a video and at the **reaction**, the change from the five seconds before.

![Difference between two clips, depending on what they share](results/figure2_pairs.png)

*100% means two people watching two different videos. In level, one person stays close to themselves (24%), and two people who share the video and the feelings do not get closer (102%). Only when each person's average is removed does a faint shared trace appear (92%).*

| Predicting a new person, after their first five clips | Levels | Reactions |
|---|---|---|
| Error compared with the average of other viewers | **47% lower** (42 to 51) | **2% lower** (0.4 to 2.6) |
| The same, with somebody else's five clips | 32% higher | 3% higher |
| Example: average error on heart rate | 8.1 → 3.7 beats/min | 2.9 → 2.8 beats/min |

So this kind of calibration mostly teaches a model *who* is watching, and very little about how they respond. Studies that report a gain from calibration should show the two parts separately. Brackets are 95% intervals.

## Try it

Python 3.12. No dataset needed for the first two commands.

```bash
pip install -r requirements.txt

python process.py --demo        # whole analysis on made-up people, under a minute
python process.py --figures     # redraw the paper's figures from results/results.json
```

Each command writes to its own folder inside `out/`.

With [access to the dataset](#data), one command measures the recordings and runs every test (about 10 minutes on a laptop for 100 people):

```bash
python process.py --data path/to/dataset --people people.txt
```

The paper uses 100 of the people in the dataset. We do not publish their codes; ask us for the list to get exactly the same numbers. Without `--people`, the command uses everyone in the same two campaigns, including people we had held out, so the numbers will differ.

To check the code: `python -m unittest discover tests` (about a minute)

## How it works

1. **Signals to numbers.** Each signal becomes one slow curve. Each clip gives a level and a reaction.
2. **Pairs of clips.** We compare clips that share the person, the video, or nothing. This shows what makes two recordings alike.
3. **A new person.** Each person is left out and predicted from the others, then corrected with their own first clips. The fewer the clips, the smaller the correction. As a control we use somebody else's clips.

## Files

```
process.py              run everything (also the entry point of the HABS platform)
physiotrust/
    signals.py          recordings to eight numbers per clip
    analysis.py         the tests
    figures.py          the three figures
results/                results.json and the figures, averages only
paper/  slides/         the paper and the presentation
docs/                   analysis plan, dataset paper, hackathon guidelines
tests/                  checks on made-up data with known answers
```

## Data

The [HABS dataset](https://huggingface.co/datasets/HABSteam/multimodal-eeg-emotion) is available on request and is described in [DATASET.md](DATASET.md). You need `labels_train.csv` and the `PREPROCESSED` folder. This repository contains no individual results. The file `clips.csv` that the command writes holds individual data: keep it private.

## Limits

- One session per person. Part of "the person" may be how the sensors were placed that day. On average, the signal just before each video predicts its level about as well as five clips do (53% lower error).
- We had already worked on these recordings during the hackathon, so this is not an independent confirmation.
- We only learned a personal average. A model of how a person responds to different videos may do better on reactions.
- Ten-second clips and simple measures. Longer videos or richer measures may show more of the video.

## Team

Élodie Floret, Abdoul Sattar Hasmath and Abdelkarim Douadjia. Mentor: Domenico Guarino.

This is the version revised after the hackathon, in January 2027. What we submitted in December, including the video, is in the [submission release](https://github.com/AbdelkarimDouadjia/HABS_Hackaton_2026_HKE/releases/tag/habs2026-submission), and all our earlier experiments are in the [archive](https://github.com/AbdelkarimDouadjia/HABS_Hackaton_2026_HKE/tree/archive/hackathon-research-20261207).
