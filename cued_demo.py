"""Run from the EchoSpeak model folder with python cued_demo.py."""
import time

from predict import DemoModel, clip_windows, threadpool_limits, torch
from echospeak.audio import require_sounddevice
from echospeak.probe import probe_signal


def main():
    sd = require_sounddevice()
    torch.set_num_threads(2)
    print("Loading EchoSpeak...", flush=True)
    model = DemoModel()
    cfg = model.cfg
    rate = cfg.probe.sample_rate
    probe = probe_signal(cfg.probe, cfg.data.window_s)
    print("Choose a word silently: " + ", ".join(model.classes[:4]))
    while True:
        answer = input("Press Return for a trial, or type q to quit: ")
        if answer.strip().lower() == "q":
            return
        for number in (3, 2, 1):
            print(number, flush=True)
            time.sleep(1)
        audio = sd.playrec(probe, samplerate=rate, channels=1, dtype="float32")
        try:
            print("MOUTH THE WORD NOW (once)", flush=True)
            status = sd.wait()
        finally:
            sd.stop()
        if status:
            print(f"Audio stream issue ({status}). Please repeat this trial.")
            continue
        print("Time is up. Checking...", flush=True)
        windows = clip_windows(audio[:, 0], rate, cfg)
        scores = model.predict_windows(windows)[0]
        index = int(scores.argmax())
        print(f"Prediction: {model.classes[index]}   Score: {scores[index]:.2f}\n")


if __name__ == "__main__":
    try:
        with threadpool_limits(limits=1, user_api="blas"):
            main()
    except (KeyboardInterrupt, EOFError):
        print("\nDemo ended.")
