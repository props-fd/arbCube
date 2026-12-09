"""Three-head move, stage and path-length predictors for the 3x3 cube.

Sticker colors are in Kociemba URFDLB row-major order. Each turn angle is
clockwise, half, inverse, in that order. Move classes are URFDLBxyz.
"""
from itertools import permutations, product
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

FACES = 'URFDLB'
NORMALS = np.array([(0,1,0),(1,0,0),(0,0,1),(0,-1,0),(-1,0,0),(0,0,-1)],np.int8)
STAGES = ['Cross','F2L 1','F2L 2','F2L 3','F2L 4','OLL','PLL']
def geometry():
    slots=[]
    for f,n in enumerate(NORMALS):
        for r,c in product((-1,0,1),repeat=2):
            pos=((c,1,r),(1,-r,-c),(c,-r,1),(c,-1,-r),(-1,-r,c),(-c,-r,-1))[f]
            slots.append((pos,tuple(n)))
    pos=np.asarray([p for p,_ in slots]); norm=np.asarray([n for _,n in slots])
    diff=np.abs(pos[:,None]-pos[None]).sum(-1);same=(norm[:,None]==norm[None]).all(-1)
    face=(diff==1)&same;cubie=(diff==0)&~same
    return slots, np.stack((face,cubie))
SLOTS, RELATIONS=geometry()

def symmetries():
    """All signed permutation matrices. Move labels conjugate with the sticker permutation."""
    slots={k:i for i,k in enumerate(SLOTS)}
    axes=[(1,0,0),(0,1,0),(0,0,1)]; normals=[tuple(n) for n in NORMALS]
    gathering=[];palette=[];actions=[]
    for order in permutations(range(3)):
        for signs in product((1,-1),repeat=3):
            q=np.eye(3,dtype=int)[:,order]*np.array(signs)
            det=round(np.linalg.det(q))
            dest=[slots[(tuple(q@p),tuple(q@n))] for p,n in SLOTS]
            gathering.append(np.argsort(dest))
            col=[normals.index(tuple(q@n)) for n in NORMALS];palette.append(col)
            move=[]
            for m in range(27):
                face,power=divmod(m,3); orientation=det
                if face<6: target=col[face]
                else:
                    axis=q@axes[face-6];nz=np.flatnonzero(axis)[0]
                    target=6+nz;orientation*=int(axis[nz])
                move.append(3*target+(power if orientation==1 else 2-power))
            actions.append(move)
    return tuple(torch.from_numpy(np.array(x)).long() for x in (gathering,palette,actions))

class RelationalLayer(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.center=nn.Linear(width,width)
        self.message=nn.ModuleList([nn.Linear(width,width,bias=False) for _ in range(2)])
    def forward(self,x,means):
        return F.relu(self.center(x)+self.message[0](means[0]@x)+self.message[1](means[1]@x))

class GINELayer(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.types=nn.Parameter(torch.empty(2,width));nn.init.normal_(self.types,std=.1)
        self.eps=nn.Parameter(torch.zeros(()))
        self.mlp=nn.Sequential(nn.Linear(width,width),nn.ReLU(),nn.Linear(width,width))
    def forward(self,x,adjs):
        # Since edge embeddings only depend on relation, per-neighbor ReLU can precede summation.
        agg=adjs[0]@F.relu(x+self.types[0])+adjs[1]@F.relu(x+self.types[1])
        return F.relu(self.mlp((1+self.eps)*x+agg))

class GATv2Layer(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.src=nn.Linear(width,width,bias=False);self.dst=nn.Linear(width,width,bias=False)
        self.rel=nn.Embedding(3,width);self.score=nn.Linear(width,1,bias=False)
        self.bias=nn.Parameter(torch.zeros(width))
    def forward(self,x,nbr,etype,mask):
        src=self.src(x)[:,nbr];dst=self.dst(x).unsqueeze(2)
        alpha=self.score(F.leaky_relu(src+dst+self.rel(etype),.2)).squeeze(-1)
        alpha=alpha.masked_fill(~mask,-1e9).softmax(-1)
        return F.elu((alpha.unsqueeze(-1)*src).sum(2)+self.bias)

class Policy(nn.Module):
    def __init__(self,kind='rgcn',width=24,drop_cubie=False):
        super().__init__()
        self.config={'kind':kind,'width':width,'drop_cubie':drop_cubie}
        self.kind=kind
        adj=RELATIONS.copy()
        if drop_cubie:adj[1]=False
        self.register_buffer('adj',torch.tensor(adj,dtype=torch.float32))
        self.register_buffer('means',self.adj/self.adj.sum(-1,keepdims=True).clamp(min=1))
        neighbors=[];types=[]
        for dest in range(54):
            ix=np.arange(54)[adj[:,dest,:].any(0)]
            neighbors.append([dest,*ix]);types.append([2,*[int(adj[1,dest,i]) for i in ix]])
        deg=max(map(len,neighbors))
        self.register_buffer('nbr',torch.tensor([ns+[0]*(deg-len(ns)) for ns in neighbors]))
        self.register_buffer('etype',torch.tensor([ts+[0]*(deg-len(ts)) for ts in types]))
        self.register_buffer('mask',torch.tensor([[True]*len(ns)+[False]*(deg-len(ns)) for ns in neighbors]))
        if kind=='mlp':
            self.flat=nn.Sequential(nn.Linear(54*6,96),nn.ReLU(),nn.Linear(96,2*width),nn.ReLU())
        else:
            self.color=nn.Embedding(6,width);self.slot=nn.Parameter(torch.empty(54,width))
            nn.init.normal_(self.slot,std=.2)
            self.register_buffer('goal',torch.arange(6).repeat_interleave(9))
            # Canonical goal-relative matching is invariant to signed geometric symmetries.
            self.match_bias=nn.Parameter(torch.empty(width));nn.init.normal_(self.match_bias,std=.1)
            if kind=='transformer':
                self.layers=nn.TransformerEncoder(nn.TransformerEncoderLayer(width,4,2*width,
                      batch_first=True,dropout=0.),num_layers=2,enable_nested_tensor=False)
            else:
                layer={'rgcn':RelationalLayer,'gine':GINELayer,'gatv2':GATv2Layer}[kind]
                self.layers=nn.ModuleList([layer(width) for _ in range(2)])
        self.shared=nn.Sequential(nn.Linear(width*2,64),nn.ReLU())
        self.move=nn.Linear(64,27);self.stage=nn.Linear(64,7);self.cost=nn.Linear(64,1)
    def outputs(self,z):
        z=self.shared(z)
        return self.move(z),self.stage(z),self.cost(z).squeeze(-1)*30
    def embed(self,state):
        # Sum of two embeddings equals the linear projection of concatenated one-hot color and slot.
        return self.color(state.long())+self.slot+(state==self.goal).float().unsqueeze(-1)*self.match_bias
    def forward(self,state):
        if self.kind=='mlp':
            return self.outputs(self.flat(F.one_hot(state.long(),6).flatten(1).float()))
        h=self.embed(state)
        if self.kind=='transformer':
            h=self.layers(h)
        else:
            for layer in self.layers:
                if self.kind=='rgcn':h=layer(h,self.means)
                elif self.kind=='gine':h=layer(h,self.adj)
                else:h=layer(h,self.nbr,self.etype,self.mask)
        return self.outputs(torch.cat([h.mean(1),h.amax(1)],1))
def load_policy(checkpoint,device='cpu'):
    ckpt=torch.load(Path(checkpoint),map_location=device,weights_only=True)
    model=Policy(**ckpt['config']).to(device)
    model.load_state_dict(ckpt['state_dict'])
    return model.eval()
@torch.inference_mode()
def predict(states,model):
    state=torch.as_tensor(np.asarray(states),dtype=torch.long,device=next(model.parameters()).device)
    move,stage,remaining=model(state)
    return tuple(t.cpu().numpy() for t in (move,stage,remaining.clamp(min=0)))
