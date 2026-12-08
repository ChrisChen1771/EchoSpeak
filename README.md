# EchoSpeak demo model

## Dataset

[Download the EchoSpeak dataset from Google Drive](https://drive.google.com/file/d/19_kD2ZaRv3kCTexc1-a9NBfvhtZvryej/view?usp=sharing).

Classify **BACK, BANANA, GO, STOP, REST, CHEWING, YAWNING, TALKING** on a three-second trial from the EchoSpeak Recording Kit. The default returns the most likely label. The automatic-action gate can also withhold a low-confidence word.

[Accuracy and confusion matrices](REPORT.md) · [Previous test matrix](test-confusion.png) · [Development matrix](dev-confusion.png)

## Classify one recording

Extract the full ZIP and open a terminal inside the extracted folder. The package includes trained weights. Use Python 3.12 and the versions in the included requirements file.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python predict.py --wav /path/to/data/raw/jerry/S1/clips/0036_BACK.wav
```

Append `--previous` to the WAV or live command to use the earlier eight-label model from the same package.

Replace the example path with an existing WAV from the kit. Each WAV needs the ultrasonic probe recording and the kit's cue timing. The console prints a top label, a score and an action decision. For display-only microphone mode, install the audio extra and run the following command. The report gives offline results.

```sh
python -m pip install -e './EchoSpeak[audio]'
python predict.py --live
```

## Enroll one presenter

Use the recording kit’s dataset manifest and an earlier labeled session from that person. The command below takes the earliest three probe-on recordings of each label, 24 clips in total. The presenter can also supply 1, 5 or 10 per label. Pick a new path for the saved profile.

```sh
python predict.py --enroll /path/to/data/manifest.csv --participant jerry --session S1 --shots 3 --save-profile jerry-s1.npz
python predict.py --profile jerry-s1.npz --wav /path/to/a/new/trial.wav
```

An enrolled profile is for cued WAV trials. It adjusts scores using examples from the same presenter. Compare performance on a later session. The demonstration checkpoint was trained on Jerry, so a fresh session is needed to try it on a new Jerry recording.

## Reproduce the results

```sh
python reproduce_results.py
```

This repeats the development selection and checks both sets of confusion counts and gate results using the included nominee predictions. The report also includes a separate replay of continuous activities. It works with the ZIP alone. The files in `experiments` include the speaker split, trial metadata, nomination results, training scripts, and the out-of-fold and final predictions for every family. The normalized confusion CSV reports fractions between 0 and 1 alongside integer counts and row totals.

## Refit using the recordings

```sh
python refit.py --manifest /path/to/data/manifest.csv --out ./refitted-models
python predict.py --models ./refitted-models --wav /path/to/a/new/trial.wav
```

The refit uses the eight designated development participants and only the eight eligible labels. The output directory must be new. Supplying an existing EchoSpeak feature cache with `--feature-cache` skips repeated WAV processing. The settings, thresholds and enrollment parameters come from the original development study. A new dataset with different speaker IDs requires an updated split and fresh validation for those settings.

The earlier vocabulary atlas remains available as a separate release. This package trains and evaluates the original four-word demo.
