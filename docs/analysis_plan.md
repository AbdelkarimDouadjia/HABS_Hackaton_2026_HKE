# Analysis plan

Written on 1 January 2027, before any result below was computed.
We had already explored these recordings during the hackathon, so this is a
focused re-analysis of known data and not an independent confirmation.

## Question

When two people watch the same short video and report the same feelings, do
their bodies respond alike? If not, how many clips does a model need to learn
a new person?

## Statement to test

The signals recorded during a ten-second video depend more on **who** is
watching than on **what** is being watched. A few clips from a new person
should therefore predict that person's later signals better than the average
of other viewers does.

Supporting assumptions: body signals partly reflect what a viewer experiences,
and people differ in their usual level of each signal.

## Data

- People in recruitment campaigns 2 and 4 with a first-session recording.
  The other campaigns were set aside or unavailable during the hackathon and stay unused.
- Clips with both markers in the recording, lasting 7 to 12 s, with the
  previous clip ending at least 5 s before the new one starts.

## Measures

Each signal becomes one slow curve, sampled four times per second.

| Signal | Curve |
|---|---|
| Brain (EEG) | alpha share: 8-13 Hz power over 1-40 Hz power at the back of the head, in decibels |
| Heart (ECG) | heart rate, beats per minute |
| Skin | log skin conductance |
| Breathing | log breathing depth (envelope of the 0.1-0.5 Hz belt signal) |

- **Level**: mean of the curve during the clip.
- **Reaction**: level minus the mean of the 5 s before the clip.

That gives eight measures. Each is centred on its campaign mean, divided by
its standard deviation, and limited to four standard deviations.

## Test 1. Same video, same feeling, same body?

Take pairs of clips within a campaign and compute half the mean squared
difference, where 100% is two different people watching two different videos.

- same person, different videos
- different people, same video, similar feelings (arousal and valence both within 1 point of 9)
- different people, same video, different feelings (either rating 3 points apart or more)

The same pair differences give the share of variance due to the person, the
video, and the remainder.

## Test 2. Learning a new person (primary test)

Each person is left out in turn and predicted from everyone else.

- **Reference, "average viewer"**: campaign mean plus the average response of
  other people to that video, pulled toward zero when few people saw it.
- **Calibrated**: the reference plus the person's own average offset in their
  first *k* clips, pulled toward zero when *k* is small. The amount of pull
  comes from the other people only.
- **Uncorrected offset**: the same without the pull toward zero.
- **Wrong person**: calibrated with somebody else's first clips.

Every *k* (0, 1, 2, 3, 5, 10) is scored on the same clips, number 11 onwards.

**Primary result**: relative drop in mean absolute error at *k* = 5 against the
average viewer, averaged over the eight measures, with a 95% interval from
resampling people. The statement holds if the interval is above zero and the
wrong-person version does not help.

Levels and reactions are also reported separately.

## Test 3. Does position in the session matter?

Each person's slope of each measure against clip position, after removing the
video effect, averaged over people with a 95% interval.

## Test 4. Why did resting breathing help us earlier?

For people who also have a resting recording: correlation across people
between the resting level and the level during clips, for each signal.

## What we will not claim

No emotion is decoded, no cause is established, and the "person" share also
contains that day's sensor placement because only one session is used.

---

## Changes made after the first run

The text above is unchanged since it was committed. Two independent checks of
the first run led to these changes.

**Corrections**
- The sample is not "everyone in campaigns 2 and 4". It is the 100 people of
  these campaigns whose recordings we had used for development (68 and 32).
  People we had held out during the hackathon, and all of campaign 1, were not measured.
- Campaigns are averaged with the same weights for every kind of pair. The first
  version mixed them unevenly.
- The drop in error is computed for each measure and then averaged, as the plan
  says. The first version divided two averages (28% over
  all measures; the final value is 24%).
- Test 2 now works in the original units, without limiting outliers.
- Parts of a recording where a sensor gives no signal (belt not moving, flat
  brain channel) count as missing.
- In one person every heartbeat was counted twice. We raised the detection
  threshold for everyone. This one was done before the first run.
- A clip is kept only if no event of any kind was marked in the five seconds
  before it. The plan only asked for the previous clip to have ended.

**Additions**, decided after seeing the first results
- A baseline that ends two seconds before the video, because alpha waves change
  about two seconds early, and heart rate and breathing up to four. This baseline
  avoids only part of the early change.
- Each campaign on its own.
- Test 1 after removing each person's average.
- Three more comparisons in Test 2: everybody else's first clips (is there a
  start-of-session effect?), the signal just before the same video, and the best
  that any personal average could do.
