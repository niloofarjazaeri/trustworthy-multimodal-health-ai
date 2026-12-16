"""PPG-DaLiA windows; load only trusted official pickle files."""
from pathlib import Path
import pickle
import numpy as np
import torch
from torch.utils.data import Dataset, ConcatDataset, DataLoader

class SubjectDataset(Dataset):
    def __init__(self, path, subject):
        with open(path,'rb') as f: d=pickle.load(f, encoding='latin1')
        w=d['signal']['wrist']
        self.ppg=np.asarray(w['BVP'],dtype=np.float32).reshape(-1,1)
        self.acc=np.asarray(w['ACC'],dtype=np.float32)
        self.y=np.asarray(d['label'],dtype=np.float32).reshape(-1)
        self.subject=subject
        n=min((len(self.ppg)-512)//128+1,(len(self.acc)-256)//64+1)
        if n<len(self.y): raise ValueError(f'S{subject}: signals shorter than labels; verify alignment')
        if self.acc.ndim!=2 or self.acc.shape[1]!=3: raise ValueError('Expected three ACC axes')
        self.indices=np.flatnonzero(np.isfinite(self.y)&(self.y>0))
    def __len__(self): return len(self.indices)
    def __getitem__(self,i):
        k=int(self.indices[i]); p=self.ppg[k*128:k*128+512].T.copy(); a=self.acc[k*64:k*64+256].T.copy()
        if not (np.isfinite(p).all() and np.isfinite(a).all()): raise ValueError('Nonfinite sensor window; audit source')
        return {'ppg':torch.from_numpy(p),'acc':torch.from_numpy(a),'y':torch.tensor(self.y[k]),'subject':torch.tensor(self.subject),'window':torch.tensor(k)}

def locate(root,s):
    paths=list(Path(root).rglob(f'S{s}.pkl'))
    if len(paths)!=1: raise ValueError(f'Expected one S{s}.pkl, found {len(paths)}')
    return paths[0]

def splits(test=15):
    if test not in range(1,16): raise ValueError('test must be 1..15')
    others=[s for s in range(1,16) if s!=test]; val=others[-3]; cal=others[-2:]
    return others[:-3],[val],cal,[test]

def loaders(root,test=15,batch=128):
    return [DataLoader(ConcatDataset([SubjectDataset(locate(root,s),s) for s in group]),batch_size=batch,shuffle=i==0) for i,group in enumerate(splits(test))]
