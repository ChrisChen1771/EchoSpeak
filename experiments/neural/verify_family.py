"""Check exported probabilities against the live WAV frontend without scoring recordings."""
import argparse
import csv
from pathlib import Path
import sys

import numpy as np
import torch

from neural_family import NeuralFamily
from temporal_attention import LABELS

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, default=HERE)
    ap.add_argument('--src', type=Path, default=HERE.parents[1]/'outputs/EchoSpeak/src')
    ap.add_argument('--manifest', type=Path, default=Path('/Users/xiang1err_/Desktop/data/manifest.csv'))
    args = ap.parse_args()
    sys.path.insert(0, str(args.src))
    from echospeak.audio import open_wav_frames
    from echospeak.config import Config
    from echospeak.streaming import clip_windows
    cfg = Config()
    cfg.data.window_s = 3.
    cfg.data.eval_offset_s = 0.
    cfg.data.edge_margin_s = 0.
    cfg.train.tta_shifts_s = [0.]
    torch.set_num_threads(1)
    net = NeuralFamily(args.out/'neural_family.pt')
    data = np.load(args.out/'test_family.npz')
    np.testing.assert_array_equal(data['labels'], LABELS)
    with args.manifest.open(newline='') as f:
        files = [r['clip'] for r in csv.DictReader(f)]
    for pos in (13, len(data['ids'])//2 + 7, len(data['ids']) - 12):
        path = args.manifest.parent/files[data['ids'][pos]]
        with open_wav_frames(path) as (rate, n, read):
            bb = clip_windows(read(0, n), rate, cfg)
        p = net.predict_windows(bb)[0]
        np.testing.assert_allclose(p, data['p'][pos], atol=1e-5)
        print(f'row {pos}, maximum absolute probability difference {abs(p-data["p"][pos]).max():.3g}')


if __name__ == '__main__':
    main()
