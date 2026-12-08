# Continuous activity replay

The previous and selected gates recorded **1 and 1 false command events**, respectively, over the same **4.52 monitored minutes**. Every event was a false command because the recordings contain only continuous REST, CHEWING or TALKING. This replay measures false activations on those activities. Command detection, yawning and live microphone behavior require different recordings.

The three speakers contributed 24 probe-on takes and 2,736 windows. Each window spans 3 seconds, with a new score every 100 milliseconds. Excluding 0.35 seconds at each buzzer left 343.2 seconds of audio. The rate denominator is 271.2 seconds, from the first complete window end through the last scored window end of each take. It includes debounce and cooldown.

| Recorded activity | Takes | Monitored min | Previous events | Selected events | Previous events/min | Selected events/min |
|---|---:|---:|---:|---:|---:|---:|
| REST | 8 | 1.51 | 1 | 1 | 0.66 | 0.66 |
| CHEWING | 8 | 1.51 | 0 | 0 | 0.00 | 0.00 |
| TALKING | 8 | 1.51 | 0 | 0 | 0.00 | 0.00 |
| All | 24 | 4.52 | 1 | 1 | 0.22 | 0.22 |

## Paired checks

All 120 replay batches matched by byte hash in the two runs. Exposure also matched within every speaker and activity. Both gates required 2 consecutive windows and used a 1.5-second cooldown. The frozen score thresholds were 0.840 previously and 0.840 in the selected model.

Of the 24 paired takes, 1 triggered both models, 0 triggered only the previous model and 0 triggered only the selected model. Both gates stayed quiet in 23 takes.

| Speaker | Takes | Monitored min | Previous events | Selected events | Previous events/min | Selected events/min |
|---|---:|---:|---:|---:|---:|---:|
| carl | 12 | 2.26 | 1 | 1 | 0.44 | 0.44 |
| friendone | 6 | 1.13 | 0 | 0 | 0.00 | 0.00 |
| yang | 6 | 1.13 | 0 | 0 | 0.00 | 0.00 |

Both models issued BACK during the same REST take. Their trigger times differed by 0.0 seconds.

On the first recorded window from each speaker, a separate calculation reconstructed the five timing views and the full neural mixture. The largest absolute difference from the replay output was 2.6e-05 in the selected model and 3.3e-05 in the previous model.

Every eligible continuous take passed the replay checks.
