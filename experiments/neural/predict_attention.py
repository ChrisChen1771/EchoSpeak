"""Score an original recording-kit WAV with a temporal attention checkpoint."""
import argparse
from pathlib import Path
import sys

import numpy as np
import torch

from temporal_attention import LABELS, from_baseband, load, predict


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('wav', type=Path)
    ap.add_argument('--model', type=Path, required=True)
    ap.add_argument('--echospeak-src', type=Path, help='Directory containing the echospeak Python package.')
    args = ap.parse_args()
    if args.echospeak_src:
        sys.path.insert(0, str(args.echospeak_src))
    from echospeak.audio import open_wav_frames
    from echospeak.config import Config
    from echospeak.streaming import clip_windows
    cfg = Config()
    cfg.data.window_s = 3.
    cfg.data.eval_offset_s = 0.
    cfg.data.edge_margin_s = 0.
    cfg.train.tta_shifts_s = [0.]
    with open_wav_frames(args.wav) as (rate, n, read):
        if abs(n / rate - 3.) > .05:
            ap.error('Expected one three-second trial from the recording kit.')
        bb = clip_windows(read(0, n), rate, cfg)
    torch.set_num_threads(1)
    p = predict(load(args.model), from_baseband(bb)).mean(axis=0)
    order = np.argsort(-p)
    for ix in order:
        print(f'{LABELS[ix]:10} {p[ix]:.4f}')


if __name__ == '__main__':
    main()
