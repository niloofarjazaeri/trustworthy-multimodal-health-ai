import torch
from torch import nn

def encoder(c):
    return nn.Sequential(nn.Conv1d(c,32,9,padding=4),nn.GroupNorm(4,32),nn.GELU(),nn.MaxPool1d(2),nn.Conv1d(32,64,7,padding=3),nn.GroupNorm(8,64),nn.GELU(),nn.MaxPool1d(2),nn.Conv1d(64,64,5,padding=2),nn.GELU())

class HeartRateModel(nn.Module):
    def __init__(self,kind='fusion'):
        super().__init__(); self.kind=kind
        if kind not in ('ppg','acc','fusion','gru'): raise ValueError(kind)
        self.p=encoder(1) if kind!='acc' else None
        self.a=encoder(3) if kind in ('acc','fusion') else None
        self.gru=nn.GRU(64,64,batch_first=True) if kind=='gru' else None
        self.head=nn.Sequential(nn.Linear(130 if kind=='fusion' else 64,64),nn.GELU(),nn.Dropout(.1),nn.Linear(64,1))
    def forward(self,p,a,mask=None):
        if mask is None: mask=p.new_ones((len(p),2))
        # Per-window normalization; no test population statistics.
        p=(p-p.mean(-1,keepdim=True))/p.std(-1,keepdim=True).clamp_min(1e-5)
        # ACC remains in native units to preserve motion magnitude.
        if self.p is not None:
            x=self.p(p); x=self.gru(x.transpose(1,2))[0][:,-1] if self.gru else x.mean(-1)
        if self.a is not None: z=self.a(a).mean(-1)
        if self.kind=='fusion': h=torch.cat([x*mask[:,0:1],z*mask[:,1:2],mask],1)
        elif self.kind=='acc': h=z*mask[:,1:2]
        else: h=x*mask[:,0:1]
        return 100+30*self.head(h).squeeze(-1)
