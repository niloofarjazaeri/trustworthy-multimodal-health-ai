import pickle
import numpy as np
import torch
from healthai.data import SubjectDataset,splits
from healthai.models import HeartRateModel
from healthai.eval import spectral_hr,corrupt,subject_radius

def test_data(tmp_path):
    d={'signal':{'wrist':{'BVP':np.arange(640)[:,None], 'ACC':np.zeros((320,3))}},'label':[70,80]}
    f=tmp_path/'S1.pkl'; f.write_bytes(pickle.dumps(d)); ds=SubjectDataset(f,1)
    assert len(ds)==2 and ds[1]['ppg'][0,0]==128 and ds[1]['acc'].shape==(3,256)
    groups=splits(); assert sorted(sum(groups,[]))==list(range(1,16))

def test_models():
    p=torch.randn(2,1,512); a=torch.randn(2,3,256)
    for k in ['ppg','acc','fusion','gru']:
        m=HeartRateModel(k); out=m(p,a); assert out.shape==(2,); out.mean().backward()
    p,a,mask=corrupt(p,a,'acc_missing'); assert not a.any() and not mask[:,1].any()

def test_metrics():
    assert abs(spectral_hr(np.sin(2*np.pi*1.5*np.arange(512)/64))-90)<2
    assert np.isinf(subject_radius(np.array([1,2]),np.array([1,3]),np.array([1,2])))
