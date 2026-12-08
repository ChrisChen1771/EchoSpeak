"""Inference-time averaging of time-shifted and tempo-varied echoes."""
import numpy as np

from echo_kernel import adjust
from prior_models import cross,prior

IDENTITY=(1.,0.)
VIEWS={'identity':IDENTITY,'earlier':(1.,-.045),'later':(1.,.045),
       'faster':(.9,0.),'slower':(1.1,0.)}
FAMILIES={'shift':('identity','earlier','later'),
          'tempo':('identity','faster','slower'),
          'both':('identity','earlier','later','faster','slower')}


def view_cross(image,direction,model,name):
    transform=VIEWS[name]
    return cross(adjust(image,transform),adjust(direction,transform),model)


def combine(kernels,model,method):
    if method=='scores':
        # Scores are linear in each cross-kernel; all three heads see the same TTA views.
        ka=np.mean([k[0] for k in kernels],axis=0)
        kr=np.mean([k[1] for k in kernels],axis=0)
        return prior(ka,kr,model)
    return np.mean([prior(ka,kr,model) for ka,kr in kernels],axis=0)


def predict_arrays(image,direction,model,recipe,identity=None):
    kernels=[]
    for name in FAMILIES[recipe['family']]:
        k=identity if name=='identity' and identity is not None else view_cross(image,direction,model,name)
        kernels.append(k)
    return combine(kernels,model,recipe['pool'])


def predict_baseband(bb,model,recipe):
    from echospeak.image_cnn import features as doppler
    from echospeak.temporal_cnn import features as temporal
    return predict_arrays(doppler(bb),temporal(bb,directional=True),model,recipe)
