"""Graph and parameter-matched self-message models conditional on the last two turns.

The human-only Markov prior is a training-data estimate. State- and history-dependent
residual logits learn which next moves the current cube and hand position favor.
"""
import numpy as np
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from policy import Policy,SLOTS
class HistoryPolicy(Policy):
    def __init__(self,use_edges=True,width=24):
        super().__init__('rgcn',width)
        self.config={'use_edges':use_edges,'width':width}
        # A face layer contains all sticker slots incident to a piece that would rotate.
        pos=np.asarray([p for p,_ in SLOTS])
        normals=np.asarray([SLOTS[9*f][1] for f in range(6)])
        layer=torch.from_numpy((normals@pos.T==1).astype(np.float32))
        self.register_buffer('face_layer',layer/layer.sum(1,keepdims=True))
        self.register_buffer('prior',torch.zeros(28,28,27))
        self.register_buffer('identity_adj',torch.eye(54).expand(2,-1,-1).clone())
        self.orientation=nn.Embedding(6,width)
        self.shared=nn.Sequential(nn.Linear((6+6+2)*width+56,96),nn.LayerNorm(96),nn.ReLU(),
                                  nn.Linear(96,64),nn.ReLU())
        self.move=nn.Linear(64,27)
    def forward(self,state,history=None):
        if history is None:history=torch.full((len(state),2),27,dtype=torch.long,device=state.device)
        state=state.long();centers=state[:,4::9].repeat_interleave(9,dim=1)
        h=self.color(state)+self.slot+self.orientation(centers)+(state==centers).float().unsqueeze(-1)*self.match_bias
        adjacency=self.means if self.config['use_edges'] else self.identity_adj
        for layer in self.layers:h=layer(h,adjacency)+h
        within_face=h.reshape(len(state),6,9,-1).mean(2).flatten(1)
        within_layer=(self.face_layer@h).flatten(1)
        z=torch.cat([within_face,within_layer,h.mean(1),h.amax(1),F.one_hot(history,28).flatten(1).float()],1)
        m,s,d=self.outputs(z)
        return m+self.prior[history[:,0],history[:,1]],s,d
def open_history_policy(path,device='cpu'):
    ck=torch.load(Path(path),map_location=device,weights_only=True)
    config=dict(ck['config'])
    family=config.pop('family',None)
    if family=='cubie_ensemble':
        from cubie_policy import CubieEnsemble
        model=CubieEnsemble(**config).to(device)
    elif family=='cubie':
        from cubie_policy import CubiePolicy
        model=CubiePolicy(**config).to(device)
    else:
        model=HistoryPolicy(**config).to(device)
    model.load_state_dict(ck['state_dict'])
    return model.eval()
@torch.inference_mode()
def predict_history(states,context,model):
    """context has two preceding canonical actions in chronological order, using 27 for absent."""
    dev=next(model.parameters()).device
    x=torch.as_tensor(np.asarray(states),device=dev);h=torch.as_tensor(np.asarray(context),device=dev,dtype=torch.long)
    m,s,d=model(x,h)
    return tuple(v.cpu().numpy() for v in (m,s,d.clamp(min=0)))
