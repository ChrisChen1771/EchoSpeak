# EchoSpeak eight-label demo evaluation

The demo recognizes the silently mouthed words **BACK, BANANA, GO, STOP** alongside **REST, CHEWING, YAWNING, TALKING**. Every word prediction competes against all eight labels. The previous model is the four-word demo from the eight- and nine-label vocabulary study (case 8-017).

The selected model recognized **209/320 test clips (65.3%)**, three more than the previous model. It recognized **85/160 exact words (53.1%)**, two fewer. The previous checkpoint has the better GO and STOP results on those three people. For Jerry as the presenter, the selected checkpoint has the stronger development result on his recordings. Both are included in the same package.

## Same speakers and recordings

| Evaluation | Measure | Previous | Selected | Change, percentage points |
|---|---|---:|---:|---:|
| Development | Exact word | 320/560 (57.1%) | 335/560 (59.8%) | +2.68 |
| Development | Activity | 385/560 (68.8%) | 394/560 (70.4%) | +1.61 |
| Development | All eight labels | 705/1120 (62.9%) | 729/1120 (65.1%) | +2.14 |
| Previous test | Exact word | 87/160 (54.4%) | 85/160 (53.1%) | -1.25 |
| Previous test | Activity | 119/160 (74.4%) | 124/160 (77.5%) | +3.12 |
| Previous test | All eight labels | 206/320 (64.4%) | 209/320 (65.3%) | +0.94 |

Development predictions kept every session of a participant in the same held-out fold. Four folds covered eight people. The final model trained on 1,120 eligible development clips. The previously evaluated test comprises 320 eligible clips from three other people, with 40 clips per label. Every probe-on baseband had a distinct signal checksum. The four omitted words were excluded from fitting and from these accuracy denominators.

| Previous test label | Previous correct | Selected correct | Difference, clips |
|---|---:|---:|---:|
| BACK | 22/40 (55.0%) | 22/40 (55.0%) | +0 |
| BANANA | 22/40 (55.0%) | 24/40 (60.0%) | +2 |
| GO | 16/40 (40.0%) | 15/40 (37.5%) | -1 |
| STOP | 27/40 (67.5%) | 24/40 (60.0%) | -3 |
| REST | 32/40 (80.0%) | 33/40 (82.5%) | +1 |
| CHEWING | 29/40 (72.5%) | 29/40 (72.5%) | +0 |
| YAWNING | 29/40 (72.5%) | 29/40 (72.5%) | +0 |
| TALKING | 29/40 (72.5%) | 33/40 (82.5%) | +4 |

Of the 40 actual GO clips, the previous model called 7 YAWNING and the selected model called 11 YAWNING. The reverse error occurred on 1 and 3 actual yawns, respectively.

[Development confusion matrices](dev-confusion.png) · [Previous test confusion matrices](test-confusion.png) · [Counts and row percentages](confusion_counts.csv) · [Paired predictions](paired_predictions.csv)

## Variation across people

| Previous test participant | Previous exact words | Selected exact words | Previous overall | Selected overall |
|---|---:|---:|---:|---:|
| carl | 48/80 (60.0%) | 46/80 (57.5%) | 111/160 (69.4%) | 114/160 (71.2%) |
| friendone | 26/40 (65.0%) | 24/40 (60.0%) | 59/80 (73.8%) | 57/80 (71.2%) |
| yang | 13/40 (32.5%) | 15/40 (37.5%) | 36/80 (45.0%) | 38/80 (47.5%) |

The selected model corrected 15 previous errors and introduced 12 new errors on the same clips. Among words it corrected 6 and introduced 8. The three test speakers had been evaluated during earlier project decisions. New people would be needed to measure independent generalization.

## Jerry as the presenter

With both of Jerry’s sessions held out of model fitting, the previous classifier got 45/80 (56.2%) words and 100/160 (62.5%) overall. The selected classifier got **49/80 (61.2%)** words and **108/160 (67.5%)** overall. Jerry contributed to development model selection. This is evidence for choosing a presenter, based on the existing recordings.

| Jerry’s actual word | Previous correct | Selected correct |
|---|---:|---:|
| BACK | 18/20 | 17/20 |
| BANANA | 10/20 | 13/20 |
| GO | 4/20 | 7/20 |
| STOP | 13/20 | 12/20 |

With ten first-session examples per label for enrollment, the selected classifier improved on Jerry’s second session from 22/40 to 26/40 exact words and from 47/80 to 52/80 overall.

## Training experiments

| Development candidate | Exact words | Overall | Speaker-balanced selection score | Final weight |
|---|---:|---:|---:|---:|
| Previous motion-kernel ensemble | 320/560 (57.1%) | 705/1120 (62.9%) | 58.2% | 50.0% |
| Alternative margin and ridge classifiers | 310/560 (55.4%) | 654/1120 (58.4%) | 55.6% | 0.0% |
| Carrier-resolved Doppler and spatial covariance | 277/560 (49.5%) | 652/1120 (58.2%) | 51.9% | 0.0% |
| Locally aligned movement templates | 243/560 (43.4%) | 602/1120 (53.8%) | 47.5% | 0.0% |
| Three-seed temporal attention (40 epochs each) | 304/560 (54.3%) | 675/1120 (60.3%) | 54.7% | 25.0% |
| Temporal mixer (18-epoch supervised control) | 291/560 (52.0%) | 631/1120 (56.3%) | 52.9% | 0.0% |
| Time-shifted and stretched views at prediction | 316/560 (56.4%) | 703/1120 (62.8%) | 58.0% | 25.0% |

The selected model gives 50% weight to the previous classifier on the observed clip, 25% to three independently trained attention networks, and 25% to the previous classifier averaged over five shifted or stretched views including the original. The metric learner and masked pretraining received zero weight.

The 121,073-parameter attention network was evaluated with the same initialization and training schedule at three durations. Time shifts, rate changes, time masking and same-label mixing across training speakers were applied during supervised training. The 40-epoch model was also retrained from two additional seeds. The separate metric learner predicts a training speaker’s label using prototypes from other speakers.

| Epochs | Correct words out of 560 | Correct clips out of 1,120 |
|---:|---:|---:|
| 16 | 274 | 638 |
| 40 | 288 | 649 |
| 80 | 299 | 657 |

A separate network spent 72 epochs reconstructing hidden sections of eligible training trajectories. After 36 supervised epochs it recognized 295 words and 651 total development clips. The matched 36-epoch model trained from scratch recognized 298 words and 644 clips. [Detailed comparison](experiments/pretrain/selection.json)

Candidate families used the same four speaker folds. For the final blend, each speaker received equal weight and the score averaged exact-word and overall accuracy. The search used weights in increments of 25%, plus the equal-weight blend, and required at least the previous pooled development counts on words and overall. The blend was locked before scoring the previously evaluated test speakers.

As a sensitivity check, blend weights were chosen using three development folds and scored on the omitted fold, repeated four times. Together these predictions differed from the previous model by +6 correctly recognized words and +7 correct clips. The underlying candidate recipes had already been developed on these speakers. This check measures sensitivity to the choice of blend weights.

## Optional speaker enrollment for a cued demo

The speaker-independent model can be adjusted using labeled recordings from an earlier session. At each size we took the earliest examples of every label from session one and scored all 80 retained clips in session two. Six development participants had both sessions (480 clips); only Carl had both sessions in the previous test (80 clips). Each speaker’s development predictions came from their held-out fold. A single adjustment strength was selected across all four sizes using development speakers.

| Clips per label from session one | Development exact words | Development overall | Carl exact words | Carl overall |
|---:|---:|---:|---:|---:|
| 0 | 149/240 (62.1%) | 318/480 (66.2%) | 21/40 (52.5%) | 52/80 (65.0%) |
| 1 | 147/240 (61.2%) | 318/480 (66.2%) | 21/40 (52.5%) | 53/80 (66.2%) |
| 3 | 149/240 (62.1%) | 318/480 (66.2%) | 19/40 (47.5%) | 50/80 (62.5%) |
| 5 | 153/240 (63.8%) | 323/480 (67.3%) | 19/40 (47.5%) | 52/80 (65.0%) |
| 10 | 158/240 (65.8%) | 335/480 (69.8%) | 21/40 (52.5%) | 53/80 (66.2%) |

This comparison measures a returning presenter. The reference session is an additional labeled input. The shipped classifier includes Jerry’s development recordings in training, so scoring Jerry’s existing second session with the shipped checkpoint cannot reproduce Jerry’s held-out result.

## Automatic command triggering

The uncalibrated-speaker gate uses a score threshold of 0.84 chosen on development. The target allowed at most 2% false word outputs separately on everyday activities and the four excluded words. On the earlier test, the gate correctly emitted 10/160 intended words, emitted the wrong word on 0, and withheld 150. It fired on 0/160 activities and 5/160 omitted words. The previous 0.84 gate correctly emitted 9/160 intended words, with 0 activity and 5 omitted-word activations. Cued top-label results in the first table count every prediction.

In a separate replay of 24 continuous REST, CHEWING and TALKING takes, both models issued the same single false BACK during REST across 4.52 monitored minutes. Each stayed quiet throughout CHEWING and TALKING. [Continuous replay by speaker and activity](experiments/replay_summary.md)

[Run the model or enroll a presenter](README.md) · [Rerun the scores](reproduce_results.py) · [Refit the model](refit.py)
