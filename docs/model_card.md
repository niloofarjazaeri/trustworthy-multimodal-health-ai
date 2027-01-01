# Model card

## Overview

Small neural networks that estimate average heart rate over 8 seconds from wrist PPG (64 Hz) and three-axis acceleration (32 Hz). The output is one number in bpm. Three networks trained with different seeds are averaged, and their spread is used as an uncertainty signal.

No trained weights are published. Performance on real data has not been measured yet.

## Intended use

Research on robustness and uncertainty in wearable sensing.

Not intended for diagnosis, alarms, treatment decisions or monitoring of patients.

## Data

PPG-DaLiA: 15 participants, one recording each during daily activities, with an Empatica E4 on the wrist and a chest ECG as reference. In each fold, 12 people train the model, 2 choose the stopping epoch and 1 is tested.

Per-window PPG scaling uses only that window. The single motion scale is computed from training participants.

## Evaluation

- Main metric: MAE per participant, averaged over participants. RMSE, bias and the worst participant are also reported.
- By activity: sitting, stairs, table soccer, cycling, driving, lunch, walking, working, and transitions between them.
- By failure: missing PPG, missing motion, noisy PPG, and flat PPG from lost contact.
- Intervals: target of 90% coverage of each new person's windows, calibrated on the other participants.

## Known risks

- **Silent failure.** Networks can agree with each other and still be wrong. A low spread is not proof of a good estimate.
- **Guessing from activity.** With PPG missing, the model can only infer heart rate from movement. It will miss changes that movement does not explain, such as arrhythmia or fever.
- **Unrepresented people.** Fifteen participants cannot show how accuracy varies with age, skin tone, body size or heart conditions. PPG accuracy can depend on such factors.
- **One device.** Other sensors, sampling rates or wearing positions need new validation.
- **Reference error.** ECG-derived labels can also contain errors during strong movement.
