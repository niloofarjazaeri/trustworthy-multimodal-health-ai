import numpy as np
import torch
from scipy.signal import welch

def spectral_hr(p):
    f,power=welch(np.asarray(p).reshape(-1),fs=64,nperseg=512,nfft=2048)
    band=(f>=0.5)&(f<=3.5)
    return float(f[band][np.argmax(power[band])]*60)

def metrics(y,p):
    e=np.asarray(p)-np.asarray(y)
    return {'mae':float(np.abs(e).mean()),'rmse':float(np.sqrt((e**2).mean())), 'bias':float(e.mean())}

def corrupt(p,a,scenario='clean',severity=0.,generator=None):
    mask=p.new_ones((len(p),2))
    if scenario=='ppg_missing': mask[:,0]=0; p=torch.zeros_like(p)
    elif scenario=='acc_missing': mask[:,1]=0; a=torch.zeros_like(a)
    elif scenario=='ppg_noise': p=p+severity*p.std(-1,keepdim=True).clamp_min(1e-5)*torch.randn(p.shape,device=p.device,generator=generator)
    elif scenario!='clean': raise ValueError(scenario)
    return p,a,mask

@torch.no_grad()
def predict(model,loader,device,scenario='clean',severity=0.,seed=123):
    model.eval(); ys=[]; ps=[]; ss=[]; gen=torch.Generator(device=device).manual_seed(seed)
    for b in loader:
        p,a,m=corrupt(b['ppg'].to(device),b['acc'].to(device),scenario,severity,gen)
        ps.extend(model(p,a,m).cpu().numpy()); ys.extend(b['y'].numpy()); ss.extend(b['subject'].numpy())
    return np.array(ys),np.array(ps),np.array(ss)

def subject_radius(y,p,s,alpha=.1):
    # One score per independent calibration participant: maximum window error.
    scores=np.sort([np.max(np.abs(y[s==i]-p[s==i])) for i in np.unique(s)])
    k=int(np.ceil((len(scores)+1)*(1-alpha)))
    return float(scores[k-1]) if k<=len(scores) else float('inf')

def descriptive_radius(y,p,alpha=.1):
    # Window-level empirical interval; overlapping windows invalidate iid guarantees.
    return float(np.quantile(np.abs(y-p),1-alpha,method='higher'))
