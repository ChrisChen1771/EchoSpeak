"""Masked denoising pretraining for cued EchoSpeak ultrasonic motions."""
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

LABELS=('BACK','BANANA','GO','STOP','REST','CHEWING','YAWNING','TALKING')
CHANNELS=83
TICKS=24
WIDTH=48


def features(image,trajectory):
    """Pool pairs of 40 ms ticks after aligning signed Doppler powers to them."""
    img=np.asarray(image,dtype='f4')
    tr=np.asarray(trajectory,dtype='f4')
    if img.shape!=(len(tr),8,12,38) or tr.shape[1:]!=(51,48):
        raise ValueError('Expected Doppler (8,12,38) and directional motion (51,48) for each clip')
    grouped=img.reshape(len(img),8,4,3,38).mean(3).reshape(len(img),32,38)
    t0=np.arange(495,1421,25)/500.
    t1=np.arange(94,286,4)/100.
    pos=np.interp(t1,t0,np.arange(len(t0)))
    left=pos.astype(int)
    frac=(pos-left).astype('f4')
    aligned=(1-frac)*grouped[:,:,left]+frac*grouped[:,:,np.minimum(left+1,37)]
    z=np.concatenate((tr,aligned),axis=1).reshape(len(tr),CHANNELS,TICKS,2).mean(-1)
    return np.ascontiguousarray(z.transpose(0,2,1))


def from_baseband(bb):
    from echospeak.image_cnn import features as image
    from echospeak.temporal_cnn import features as directional
    return features(image(bb),directional(bb,directional=True))


class Mixer(nn.Module):
    """Local depthwise temporal filters plus global linear mixing across observed ticks."""
    def __init__(self):
        super().__init__()
        self.local_norm=nn.LayerNorm(WIDTH)
        self.local=nn.Conv1d(WIDTH,WIDTH,5,padding=2,groups=WIDTH)
        self.time=nn.Sequential(nn.Linear(TICKS,32),nn.GELU(),nn.Linear(32,TICKS))
        self.feature_norm=nn.LayerNorm(WIDTH)
        self.channels=nn.Sequential(nn.Linear(WIDTH,80),nn.GELU(),nn.Dropout(.10),nn.Linear(80,WIDTH))

    def forward(self,x):
        a=self.local_norm(x).transpose(1,2)
        x=x+.5*(self.local(a)+self.time(a)).transpose(1,2)
        return x+self.channels(self.feature_norm(x))


class Denoiser(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('center',torch.zeros(1,1,CHANNELS))
        self.register_buffer('scale',torch.ones(1,1,CHANNELS))
        self.project=nn.Linear(CHANNELS,WIDTH)
        self.mask_token=nn.Parameter(torch.zeros(1,1,WIDTH))
        self.position=nn.Parameter(torch.zeros(1,TICKS,WIDTH))
        nn.init.normal_(self.position,std=.02)
        self.blocks=nn.Sequential(Mixer(),Mixer(),nn.LayerNorm(WIDTH))
        self.reconstruct=nn.Sequential(nn.Linear(WIDTH,80),nn.GELU(),nn.Linear(80,CHANNELS))
        self.classify=nn.Sequential(nn.LayerNorm(WIDTH*5),nn.Dropout(.23),nn.Linear(WIDTH*5,64),
                                    nn.GELU(),nn.Dropout(.20),nn.Linear(64,len(LABELS)))

    def norm(self,x):
        g=((x-self.center)/self.scale).clamp(-6.,6.)
        local=(g-g.mean(1,keepdim=True))/(.55+g.std(1,keepdim=True))
        return .65*g+.35*local

    def encode(self,x,missing=None):
        z=self.project(x)
        if missing is not None:
            z=torch.where(missing,self.mask_token,z)
        return self.blocks(z+self.position)

    def logits(self,x):
        z=self.encode(x)
        pooled=z.reshape(len(z),4,6,WIDTH).mean(2)
        return self.classify(torch.cat((pooled,z.amax(1,keepdim=True)),1).flatten(1))

    def reconstruction_loss(self,clean):
        b,t,c=clean.shape
        grid=torch.arange(t)[None,:,None]
        starts=torch.randint(0,t-4,(b,1,3))
        lengths=torch.randint(2,6,(b,1,3))
        missing=((grid>=starts)&(grid<starts+lengths)).any(-1,keepdim=True)
        suppressed=torch.rand(b,1,c)<.18
        noisy=clean+.09*torch.randn_like(clean)+.10*torch.randn(b,1,c)
        noisy=torch.where(suppressed,torch.zeros_like(noisy),noisy)
        pred=self.reconstruct(self.encode(noisy,missing))
        weights=(missing|suppressed).float()
        err=F.smooth_l1_loss(pred,clean,reduction='none',beta=.55)
        return (err*weights).sum()/weights.sum().clamp_min(1.)


def supervised_augment(x):
    b,t,c=x.shape
    base=torch.linspace(0.,1.,t)[None,:]
    tt=((base-.3)*torch.empty(b,1).uniform_(.88,1.12)+.3+torch.empty(b,1).uniform_(-.065,.065)).clamp(0.,1.)*(t-1)
    left=tt.long(); frac=(tt-left)[:,:,None]
    batch=torch.arange(b)[:,None]
    y=x[batch,left]*(1.-frac)+x[batch,(left+1).clamp(max=t-1)]*frac
    y=y+.10*torch.randn(b,1,c)+.035*torch.randn_like(y)
    return y*(torch.rand(b,1,c)>.06)


@torch.inference_mode()
def predict_features(model,x):
    model.eval()
    xt=torch.as_tensor(np.ascontiguousarray(x),dtype=torch.float32)
    return np.concatenate([model.logits(model.norm(v)).softmax(-1).numpy() for v in xt.split(128)])


def load(path):
    state=torch.load(Path(path),map_location='cpu',weights_only=True)
    model=Denoiser()
    model.load_state_dict(state['weights'])
    assert tuple(state['labels'])==LABELS
    return model.eval()


class MaskedRecognizer:
    def __init__(self,checkpoints):
        self.models=[load(path) for path in checkpoints]

    def predict_windows(self,bb):
        z=from_baseband(bb)
        return np.mean([predict_features(net,z) for net in self.models],axis=0)
