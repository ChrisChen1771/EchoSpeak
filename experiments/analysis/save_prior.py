from pathlib import Path
import json,sys
import joblib,numpy as np,torch
from threadpoolctl import threadpool_limits
from margin_model import predict
from prior_models import compress,cross
ROOT=Path.cwd()
old=ROOT/'outputs/EchoSpeak-8-9'
cache=ROOT/'work/named_refits'
dst=ROOT/'work/further_study'
recipe=json.loads((old/'atlas_recipe.json').read_text())['selected']
assert recipe['weights']['aligned']==recipe['weights']['convolution']==recipe['word_refinement']==.5
with threadpool_limits(limits=1,user_api='blas'):
    torch.set_num_threads(2)
    store=compress(*[joblib.load(old/'models'/f'{x}_bank.joblib') for x in ['kernel','random']],'BACK_BANANA_GO_STOP')
    joblib.dump(store,dst/'prior.joblib',compress=3)
    h=joblib.load(ROOT/'work/further_margin/checkpoint.joblib')
    np.testing.assert_array_equal(np.load(cache/'dev_ids.npy')[store['rows']],h['train_ids'])
    ids=np.load(cache/'test_ids.npy')
    k=cross(np.load(cache/'test_image_cnn.npy'),np.load(cache/'test_directional.npy'),store)
    p=predict(*k,h)
    np.savez_compressed(ROOT/'work/further_margin/test.npz',p=p,ids=ids,labels=h['labels'])
