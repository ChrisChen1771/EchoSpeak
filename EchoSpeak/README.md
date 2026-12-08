# EchoSpeak

Silent command recognition from acoustic echoes, using only a laptop's built-in
speaker and microphone. COMP_SCI 396, Group 5.

The speaker emits eight tones from 18.00 to 19.75 kHz. Lip and jaw movement changes their recorded echoes. The project classifies eight silently mouthed words and four other actions from laptop audio. The frozen model classified 221 of 480 clips from three unseen participants correctly (46.0%). It identified the exact silently mouthed word in 96 of 320 word clips (30.0%). The trained model, held-out results and original EchoNet pipeline are included.

## Run the trained model

Use Python 3.12. Run these commands from the project directory. The pinned packages match the environment used to serialize and verify the trained models.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r experiment/requirements.txt
python -m pip install -e .
echospeak predict --model artifacts/echospeak.joblib ~/Desktop/data/raw/jerry/S1/clips/0006_BANANA.wav
```

The command prints the top three actions, confidence and gate decision. The supplied path is a training-corpus example for checking installation. Use a new three-second recording from the same kit to try a new prediction. On a long session WAV, `predict` scans overlapping windows and prints gated events.

| Fitted file | Training data | Intended use |
|---|---|---|
| `artifacts/evaluation.joblib` | 1,680 probe-on clips from the eight development participants | Reproduce the frozen unseen-person evaluation |
| `artifacts/echospeak.joblib` | All 2,160 probe-on clips from all 11 participants | Inference and demonstrations |

## Results and reproduction

Read the [experiment report](experiment/RESULTS.md) for 12-way accuracy, word accuracy, participant breakdowns, false activations and controls. [Dataset notes](experiment/DATA.md) document the recording protocol and known metadata discrepancy. The model archives contain fitted weights and estimators. The recordings remain in the separate data directory.

To refit the locked ensemble, score its held-out participants, replay the continuous negative takes, and produce both model files:

```bash
python -m echospeak.study fit --manifest ~/Desktop/data/manifest.csv
```

To repeat model selection and training from scratch, replace `fit` with `run`. Each candidate is trained on four participant-disjoint folds. The default output directory is `runs/participant-study`. The fixed holdout and the selection rule are recorded in [splits.json](experiment/splits.json) and [recipe.json](experiment/recipe.json). After a full `run`, rebuild its report with `python experiment/render_results.py --results runs/participant-study`. For the shipped evaluation model, the existing CLI also supports:

```bash
echospeak test --manifest ~/Desktop/data/manifest.csv --splits experiment/splits.json \
  --model artifacts/evaluation.joblib --out runs/verify
```

The generic test command groups all probe-off clips together. The study additionally reports probe-off performance on the three unseen participants separately. To try the laptop microphone with a display-only action gate, install the audio extras and start the live UI:

```bash
python -m pip install -e '.[audio]'
echospeak live --model artifacts/echospeak.joblib
```

The trained system was verified on recorded audio, including streaming playback and thresholded events. A hardware demonstration is still needed to measure end-to-end response time.

## Original pipeline

**See [plan.md](plan.md)** for the full project plan. It covers the recording
protocol, training, tuning, evaluation and the live demo.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e '.[all]'
pytest -q                     # ~15 s, no hardware needed

echospeak check                          # once: verify the laptop captures the probe and sees motion
python data_collection/collect.py        # record one participant on the main laptop (everything is automatic)
python data_collection/collect.py --reps 6 --class-reps NEXT=15   # choose clips per word/action (default 10)
```

| Folder | Use it for |
|---|---|
| [`data_collection/`](data_collection/README.md) | the main laptop; writes straight into `data/` (git-ignored) and updates `manifest.csv` and `sessions.csv` |
| [`data_collection_portable/`](data_collection_portable/README.md) | any other laptop; standalone (numpy, scipy, sounddevice only). One participant per run; send the zip and `echospeak merge` it |

| Module | Purpose |
|---|---|
| `collect.py` | collection sessions and participant UI, merging portable recordings |
| `probe.py`, `segment.py` | probe synthesis, I/Q demodulation, clip cutting |
| `features.py` | Doppler spectrogram and I/Q-trajectory features, augmentation |
| `models.py` | EchoNet: two-branch CNN + none/GRU/Transformer/TCN temporal model |
| `train.py`, `evaluate.py`, `tune.py` | training/ensembles, CV and test reports, Optuna tuning |
| `check.py`, `live.py`, `synth.py` | hardware check, live demo, synthetic data |
