"""Small 2-D convolutional net over signed ultrasonic Doppler power images."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

CLASSES = ("BACK", "MENU", "BANANA", "GO", "OKAY", "STOP", "NEXT", "APPLE",
           "REST", "CHEWING", "YAWNING", "TALKING")
SEED = 3196
EPOCHS = 14
BANDS = ((1,), (2,), (3,), (4,), (5,), (6,), (7,), (8,), (9,10), (13,14), (15,16), (17,18,19))
PRE = np.arange(90, 291, 25)
POST = np.arange(495, 1421, 25)


def features(bb):
    """Return N × 8 planes × 12 frequency bands × 38 time frames at 50 ms hops.

    Four pairs describe positive and negative Doppler separately. All windows
    start at least 112 ms after GO or end at least 40 ms before it.
    """
    bb = np.asarray(bb)
    if bb.ndim != 3 or bb.shape[1:] != (8,1500) or not np.iscomplexobj(bb):
        raise ValueError("Expected [N, 8, 1500] complex baseband at 500 Hz.")
    chunks = []
    w = np.hanning(128).astype(np.float32)
    for idx in range(0, len(bb), 32):
        h = bb[idx:idx+32]
        scale = np.median(np.abs(h[..., 20:-20]), axis=-1, keepdims=True)
        h = h / np.maximum(scale, np.maximum(1e-7, .03*np.median(scale, axis=1, keepdims=True)))
        frames = np.lib.stride_tricks.sliding_window_view(h,128,axis=-1)[:,:,np.r_[PRE, POST]-64]
        reference = (frames*w).sum(axis=-1,keepdims=True)/w.sum()
        p = np.abs(np.fft.fft((frames-reference)*w,axis=-1)/w.sum())**2
        bins = [p[..., [sign*i for i in band]].mean(axis=-1) for sign in (1,-1) for band in BANDS]
        power = np.stack(bins, axis=2)
        baseline = np.median(power[..., :len(PRE)],axis=-1,keepdims=True)
        floor = np.maximum(2e-10, .02*np.median(baseline,axis=(1,2),keepdims=True))
        absolute = np.log(power[...,len(PRE):]+floor)
        relative = absolute-np.log(baseline+floor)
        relative.sort(axis=1)
        typical = .5*(relative[:,3]+relative[:,4])
        high = relative[:,6]
        absolute = np.median(absolute, axis=1)
        shape = absolute - absolute.mean(axis=-1,keepdims=True)
        shape /= np.maximum(.5,shape.std(axis=-1,keepdims=True))
        chunks.append(np.stack([g for v in (typical, absolute, high, shape) for g in np.split(v,2,axis=1)],axis=1).astype(np.float32))
    return np.concatenate(chunks) if chunks else np.empty((0,8,len(BANDS),len(POST)),np.float32)


class ImageCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("center",torch.zeros(1,8,len(BANDS),1))
        self.register_buffer("scale",torch.ones(1,8,len(BANDS),1))
        def layer(a,b,stride=1):
            return nn.Sequential(nn.Conv2d(a,b,(3,5),stride=stride,padding=(1,2),bias=False),
                                 nn.BatchNorm2d(b),nn.GELU())
        self.encoder = nn.Sequential(layer(8,12),layer(12,20,(2,2)),layer(20,20),
                                     layer(20,32,(2,2)),layer(32,32))
        self.head = nn.Sequential(nn.Flatten(),nn.Dropout(.3),nn.Linear(32*7,64),nn.LayerNorm(64),
                                  nn.GELU(),nn.Dropout(.25),nn.Linear(64,len(CLASSES)))

    def forward(self,x):
        x=((x-self.center)/self.scale).clamp(-6.,6.)
        if self.training:
            # Stretch/shift time while leaving the physical frequency axis intact.
            b=len(x)
            affine=torch.eye(2,3).expand(b,-1,-1).clone()
            affine[:,0,0]=torch.empty(b).uniform_(.90,1.10)
            affine[:,0,2]=torch.empty(b).uniform_(-.11,.11)
            grid=F.affine_grid(affine,x.shape,align_corners=False)
            x=F.grid_sample(x,grid,padding_mode="border",align_corners=False)
            x=x+.16*torch.randn(b,1,1,1)+.07*torch.randn(b,8,1,1)
            flip=(torch.rand(b,1,1,1)<.12)
            x=torch.where(flip,x[:,[1,0,3,2,5,4,7,6]],x)
        z=self.encoder(x)
        tiles=F.adaptive_avg_pool2d(z,(2,3)).flatten(2)
        peak=z.amax(dim=(-2,-1)).unsqueeze(-1)
        return self.head(torch.cat((tiles,peak),dim=-1))


def fit_features(x,y,seed=SEED):
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    x=torch.as_tensor(x,dtype=torch.float32)
    y=torch.as_tensor(y,dtype=torch.long)
    model=ImageCNN().to(memory_format=torch.channels_last)
    model.center.copy_(x.mean((0,3),keepdim=True))
    model.scale.copy_(x.std((0,3),keepdim=True).clamp_min(.15))
    optimizer=torch.optim.AdamW(model.parameters(),lr=.0025,weight_decay=.02)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,EPOCHS,eta_min=.00025)
    for epoch in range(EPOCHS):
        model.train()
        for idx in torch.randperm(len(y)).split(96):
            if len(idx)<2:
                continue
            logits=model(x[idx].contiguous(memory_format=torch.channels_last))
            loss=F.cross_entropy(logits,y[idx],label_smoothing=.06)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),3.)
            optimizer.step()
        schedule.step()
    return model.eval()


@torch.inference_mode()
def predict_features(model,x):
    model.eval()
    return np.concatenate([model(z.contiguous(memory_format=torch.channels_last)).softmax(1).numpy()
                           for z in torch.as_tensor(x,dtype=torch.float32).split(128)]) if len(x) else np.empty((0,len(CLASSES)),np.float32)
