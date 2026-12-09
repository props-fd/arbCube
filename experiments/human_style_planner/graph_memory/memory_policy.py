"""Score next turns by retrieving nearest human training decisions in a fixed cube representation."""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F


class KeyEncoder:
    def __init__(self, root, arm, device):
        self.arm = arm
        self.device = device
        root = Path(root).resolve()
        sys.path.insert(0,str(root/"model"))
        if arm in ("graph", "rewired"):
            from history_policy import open_history_policy
            name = "cubie_graph.pt" if arm == "graph" else "cubie_rewired.pt"
            self.net = open_history_policy(root/"model/checkpoints"/name,device=device)
            self.hidden = None
            self.hook = self.net.readout.register_forward_hook(self.capture)
        elif arm != "classical":
            raise ValueError("Use graph, rewired or classical")

    def capture(self, module, inputs, result):
        self.hidden = result

    def raw(self, boards, history):
        # Hand representation explicitly retains sticker slots, center orientation and two previous actions.
        s=np.asarray(boards)
        c=s[:,4::9]
        rel=np.take_along_axis(c.argsort(1),s,axis=1)
        colors=np.eye(6,dtype=np.float32)
        moves=np.eye(28,dtype=np.float32)
        return np.concatenate((colors[rel].reshape(len(s),-1),colors[c].reshape(len(s),-1),
                               moves[history[:,-2:]].reshape(len(s),-1)),axis=1)

    def fit_pca(self, s, h):
        n=len(s)
        sums=0
        gram=0
        for lo in range(0,n,4096):
            x=self.raw(s[lo:lo+4096],h[lo:lo+4096])
            sums+=x.sum(0,dtype=np.float64)
            gram+=x.T@x
        mean=sums/n
        cov=gram/n-mean[:,None]*mean[None,:]
        _,v=np.linalg.eigh(cov)
        self.mean=mean.astype("float32")
        self.basis=np.ascontiguousarray(v[:,-160:].astype("float32"))

    @torch.inference_mode()
    def encode(self,s,h):
        keys=[]
        for lo in range(0,len(s),1024):
            b=s[lo:lo+1024];v=h[lo:lo+1024]
            if self.arm in ("graph", "rewired"):
                self.net(torch.tensor(b,device=self.device),torch.tensor(v[:,-2:].copy(),device=self.device).long())
                enc=self.hidden
            else:
                enc=torch.tensor((self.raw(b,v)-self.mean)@self.basis,device=self.device)
            keys.append(F.normalize(enc.float(),dim=1).cpu().numpy())
        return np.concatenate(keys) if keys else np.empty((0,160),np.float32)


class NeighborIndex:
    def __init__(self, root, arm, device, data=None):
        root=Path(root).resolve()
        self.encoder=KeyEncoder(root,arm,device)
        sys.path.insert(0,str(root/"temporal_policy"))
        from context_policy import prepare
        self.prepare=prepare
        if data is None:
            from run import histories
            with np.load(root/"data/human_states.npz") as ds:
                h,_=histories(ds["move"],ds["solve_id"])
                mask=ds["split"]==0
                data=ds["state"][mask],h[mask],ds["move"][mask]
        s,h,y=data
        if arm=="classical":
            self.encoder.fit_pca(s,h)
        keys=self.encoder.encode(s,h)
        self.classes=np.bincount(y,minlength=27)+1.
        self.classes/=self.classes.sum()
        self.buckets={}
        self.device=device
        for a in np.unique(h[:,-1]):
            mask = h[:,-1]==a
            self.buckets[int(a)]=(torch.tensor(keys[mask],device=device),np.asarray(y[mask]))
        self.n_keys=len(keys)

    @torch.inference_mode()
    def neighbors(self, boards, history, k=64):
        h=self.prepare(history,len(boards))
        keys=self.encoder.encode(boards,h)
        scores=np.full((len(boards),k),-np.inf,dtype=np.float32)
        labels=np.zeros((len(boards),k),dtype=np.int32)
        for previous in np.unique(h[:,-1]):
            if int(previous) not in self.buckets:
                continue
            candidates,ys=self.buckets[int(previous)]
            ii=np.flatnonzero(h[:,-1]==previous)
            nk=min(k,len(ys))
            for start in range(0,len(ii),192):
                which=ii[start:start+192]
                q=torch.tensor(keys[which],device=self.device)
                similarity=q @ candidates.T
                values,indices=torch.topk(similarity,nk,dim=1,largest=True,sorted=True)
                scores[which,:nk]=values.cpu().numpy()
                labels[which,:nk]=ys[indices.cpu().numpy()]
        return scores,labels

    def probabilities(self, neighbors, k, temperature):
        sc,lab=neighbors
        n=len(sc)
        out=np.zeros((n,27),np.float32)
        for start in range(0,n,4096):
            s=sc[start:start+4096,:k]
            labels=lab[start:start+4096,:k]
            peak=np.where(np.isfinite(s[:,0]),s[:,0],0.)
            w=np.exp((s-peak[:,None])/temperature)
            ix=np.arange(len(s))[:,None]*27+labels
            counts=np.bincount(ix.flatten(),weights=w.flatten(),minlength=len(s)*27).reshape(len(s),27)
            out[start:start+len(s)]=(counts+.1*self.classes)/(counts.sum(1,keepdims=True)+.1)
        return out


class MemoryPolicy:
    """Build training-only cosine keys once, then score supplied boards with their actual preceding moves."""
    def __init__(self,root,weights_dir,arm="graph",device="cpu"):
        root=Path(root).resolve()
        sys.path.insert(0,str(root/"temporal_policy"))
        from context_policy import ContextPolicy
        self.base=ContextPolicy(root,root/"temporal_policy/results","physical")
        self.idx=NeighborIndex(root,arm,device)
        self.settings=json.loads((Path(weights_dir)/"settings.json").read_text())[arm]

    def predict(self, states, history):
        base=self.base.predict(states,history)
        c=self.settings
        if not len(base) or c["weight"]==0:
            return base
        logits=self.idx.probabilities(self.idx.neighbors(states,history,c["k"]),c["k"],c["temperature"])
        p=(1-c["weight"])*np.exp(base)+c["weight"]*logits
        return np.log(p.clip(1e-30))

    def close(self):
        self.base.close()

