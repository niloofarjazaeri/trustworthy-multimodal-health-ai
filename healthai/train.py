import copy, random
import numpy as np
import torch
from .eval import predict,metrics
from .models import HeartRateModel

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def fit(train,val,kind='fusion',epochs=15,seed=42,dropout=0.,device=None):
    seed_all(seed); device=device or ('cuda' if torch.cuda.is_available() else 'cpu')
    model=HeartRateModel(kind).to(device); opt=torch.optim.AdamW(model.parameters(),lr=1e-3)
    lossfn=torch.nn.SmoothL1Loss(beta=5.); best=float('inf'); state=None; history=[]; stale=0
    for ep in range(epochs):
        model.train()
        for b in train:
            p,a,y=[b[k].to(device) for k in ('ppg','acc','y')]; mask=p.new_ones((len(p),2))
            if kind=='fusion' and dropout:
                r=torch.rand(len(p),device=device); mask[r<dropout/2,0]=0; mask[(r>=dropout/2)&(r<dropout),1]=0
                p=p*mask[:,0,None,None]; a=a*mask[:,1,None,None]
            opt.zero_grad(); loss=lossfn(model(p,a,mask),y); loss.backward(); opt.step()
        y,p,_=predict(model,val,device); score=metrics(y,p)['mae']; history.append(score)
        if score<best: best=score; state=copy.deepcopy(model.state_dict()); stale=0
        else: stale+=1
        if stale>=5: break
    model.load_state_dict(state); return model,history,device
