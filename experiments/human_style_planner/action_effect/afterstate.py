"""Predict the next move using the physical changes produced by each possible action."""
from pathlib import Path
import sys
import numpy as np
import torch
from torch import nn


class Geometry:
    def __init__(self,root):
        root = Path(root)
        sys.path.insert(0,str(root.resolve()))
        sys.path.insert(0,str(root.resolve()/'model'))
        from data.cube_graph import PERMS, NORMALS, P, face
        from model.cubie_policy import geometry
        pieces,pairs,axes,_ = geometry(True)
        self.corner_side = np.take_along_axis(pieces[pairs[:,0]],axes,axis=1)
        self.edge_side = pieces[pairs[:,1],:2]
        self.pieces = pieces
        # Cross edges are the four edge locations incident to the selected face.
        # The pair slots in geometry() are grouped by face in this same order.
        locations = P[pieces[:,0]]
        self.edges = np.stack([np.flatnonzero(locations[:12] @ n == 1) for n in NORMALS])
        self.corners = pairs[:,0].reshape(6,4)
        self.partners = pairs[:,1].reshape(6,4)
        self.side_a,self.side_b = np.where(np.triu(face))
        self.perms = np.concatenate([np.arange(54)[None,:],PERMS],axis=0)

    def features(self,states):
        # Row zero is the observed board. Rows 1..27 are all hypothetical one-action successors.
        all_rows = []
        for base in range(0,len(states),96):
            x = states[base:base+96,self.perms].reshape(-1,54)
            correct = x == x[:,4::9].repeat(9,axis=1)
            solved = correct[:,self.pieces].all(axis=2)
            cross = solved[:,self.edges]
            c = solved[:,self.corners]
            both = c & solved[:,self.partners]
            q = x[:,self.corner_side] == x[:,self.edge_side]
            # Sum over the four relevant slots per possible cross face, retaining both
            # one-side agreement and two-side agreement separately.
            q = q.reshape(-1,6,4,2)
            adjacent = (x[:,self.side_a]==x[:,self.side_b]).reshape(-1,6,12)
            vals = [correct.reshape(-1,6,9).sum(2),adjacent.sum(2),cross.sum(2),
                    c.sum(2),both.sum(2),q.all(3).sum(2),q.sum((2,3))]
            f = np.concatenate(vals,axis=1).astype(np.int8)
            all_rows.append(f.reshape(-1,28,42))
        return np.concatenate(all_rows)


class Ranker(nn.Module):
    def __init__(self):
        super().__init__()
        self.history = nn.Embedding(28,10)
        self.move = nn.Embedding(27,12)
        self.context = nn.Linear(42+36+40,40)
        self.successor = nn.Linear(42,40,bias=False)
        self.move_proj = nn.Linear(12,40,bias=False)
        self.score = nn.Sequential(nn.LayerNorm(40),nn.SiLU(),nn.Linear(40,24),nn.SiLU(),nn.Linear(24,1))
        self.bias = nn.Parameter(torch.zeros(27))
        self.register_buffer('scale',torch.tensor([9.,12.,4.,4.,4.,4.,8.]).repeat_interleave(6))
        self.register_buffer('action_ids',torch.arange(27))

    def forward(self,features,history,centers):
        f = features.float()/self.scale
        d = f[:,1:]-f[:,:1]
        design = torch.cat((f[:,0],self.history(history.long()).flatten(1),
                            torch.nn.functional.one_hot(centers.long(),6).flatten(1)),dim=1)
        z = self.context(design)[:,None] + self.successor(d) + self.move_proj(self.move(self.action_ids))
        return self.score(z).squeeze(-1) + self.bias


class AfterstatePolicy:
    """Use actual history and board only. Score all actions before observing the human choice."""
    def __init__(self,root,context_directory,context_results,results,arm='physical'):
        import json
        sys.path.insert(0,str(Path(context_directory)))
        from context_policy import ContextPolicy
        self.base = ContextPolicy(root,context_results,arm)
        self.net = Ranker()
        self.net.load_state_dict(torch.load(Path(results)/'ranker.pt',map_location='cpu',weights_only=True))
        self.net.eval()
        self.geometry = Geometry(root)
        self.mix = json.loads((Path(results)/'settings.json').read_text())['coefs'][arm]
        self.short = np.load(Path(root)/'model/checkpoints/boosted_prior.npy')

    @torch.inference_mode()
    def predict(self,states,previous):
        from context_policy import prepare
        states = np.asarray(states)
        h = prepare(previous,len(states))
        base = self.base.predict(states,h)
        blocks = []
        for start in range(0,len(h),384):
            s = states[start:start+384]
            hh = h[start:start+len(s)]
            f = torch.from_numpy(self.geometry.features(s))
            l = self.net(f,torch.from_numpy(hh[:,-4:]),torch.from_numpy(s[:,4::9])).log_softmax(1)
            residual = l-torch.from_numpy(self.short[hh[:,-2],hh[:,-1]])
            p = self.mix[0]*torch.from_numpy(base[start:start+len(s)]) + self.mix[1]*residual
            blocks.append(p.log_softmax(1).numpy())
        return np.concatenate(blocks) if blocks else np.empty((0,27),dtype=np.float32)

    def close(self):
        self.base.close()
