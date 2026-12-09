"""Explain F2L move predictions with PyG GNNExplainer, checking the next actual pair."""
import argparse,json
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import MessagePassing
from torch_geometric.explain import Explainer,GNNExplainer
from policy import load_policy,RELATIONS,SLOTS

class EdgeSum(MessagePassing):
    def __init__(self):
        super().__init__(aggr='add')
    def forward(self,x,edge_index,w):
        return self.propagate(edge_index,x=x,w=w)
    def message(self,x_j,w):
        return x_j*w[:,None]
class PyGPolicy(nn.Module):
    """Numerically equivalent edge-wise form of the two dense relational convolutions."""
    def __init__(self,dense):
        super().__init__()
        self.dense=dense
        self.operators=nn.ModuleList([EdgeSum(),EdgeSum()])
    def forward(self,x,edge_index,edge_type,history=None):
        # One union edge set lets a single learned mask index both relation types.
        base=self.dense
        state=x.long().reshape(1,54)
        if history is None:
            h=base.embed(state).squeeze(0)
        else:
            centers=state[:,4::9].repeat_interleave(9,dim=1)
            h=(base.color(state)+base.slot+base.orientation(centers)+(state==centers).float().unsqueeze(-1)*base.match_bias).squeeze(0)
        for i,layer in enumerate(base.layers):
            out=layer.center(h)
            for rel in range(2):
                dst=edge_index[1]
                w=(edge_type==rel).float()/base.adj[rel].sum(-1)[dst].clamp(min=1)
                out=out+self.operators[i](layer.message[rel](h),edge_index,w)
            h=F.relu(out) if history is None else F.relu(out)+h
        if history is None:
            z=torch.cat([h.mean(0),h.amax(0)]).unsqueeze(0)
        else:
            z=torch.cat((h.reshape(6,9,-1).mean(1).flatten(),(base.face_layer@h).flatten(),h.mean(0),h.amax(0),F.one_hot(history,28).flatten().float())).unsqueeze(0)
        move,_,_=base.outputs(z)
        if history is not None:
            move=move+base.prior[history[:,0],history[:,1]]
        return move
def pieces():
    cubies=defaultdict(list)
    for slot,(position,_) in enumerate(SLOTS):cubies[position].append(slot)
    return [np.array(p) for p in cubies.values() if len(p)>1]
PIECES=pieces()
def solved_pieces(s):
    goal=np.repeat(s[4::9],9)
    return {(len(ix),tuple(sorted(map(int,s[ix])))) for ix in PIECES if np.array_equal(s[ix],goal[ix])}
def identify(current,future):
    new=solved_pieces(future)-solved_pieces(current)
    pairs=[(a,b) for n,a in new for m,b in new if n==3 and m==2 and set(b).issubset(a)]
    if len(pairs)!=1:return None
    c,e=pairs[0]
    return [i for piece in PIECES if tuple(sorted(map(int,current[piece]))) in (c,e) for i in piece]
def candidates(ds,max_cases):
    results=[]
    for sid in np.unique(ds['solve_id'][ds['split']==2]):
        ix=np.flatnonzero(ds['solve_id']==sid)
        stages=ds['stage'][ix]
        seen=[]
        for j in range(1,len(stages)):
            st=stages[j-1]
            if st not in (1,2,3,4) or stages[j]<=st:continue
            start=j-1
            while start>0 and stages[start-1]==st:start-=1
            for t in range(max(start,j-4),j):
                row=ix[t]
                if ds['move'][row]>=18:continue
                target=identify(ds['state'][row],ds['state'][ix[j]])
                if target is None:continue
                seen.append((int(row),target,int(sid),int(st)))
                break
        if seen:results.append(seen[0])
    rng=np.random.default_rng(617);rng.shuffle(results)
    return results[:max_cases]
def main():
    ap=argparse.ArgumentParser();base=Path(__file__).resolve().parent
    ap.add_argument('--data',type=Path,default=base.parent/'data'/'human_states.npz');ap.add_argument('--out',type=Path,default=base)
    ap.add_argument('--history',action='store_true');ap.add_argument('--cases',type=int,default=30);ap.add_argument('--epochs',type=int,default=65)
    args=ap.parse_args();torch.manual_seed(9);torch.set_num_threads(2)
    if args.history:
        from history_policy import open_history_policy
        dense=open_history_policy(args.out/'checkpoints'/'history_graph.pt')
    else:
        dense=load_policy(args.out/'checkpoints'/'rgcn.pt')
    model=PyGPolicy(dense).eval()
    edge=torch.from_numpy(np.stack(np.where(RELATIONS.any(0)))).long();etype=torch.tensor(RELATIONS[1,edge[0],edge[1]]).long()
    with np.load(args.data) as f:ds={k:f[k] for k in ('state','stage','move','solve_id','split')}
    explainer=Explainer(model=model,algorithm=GNNExplainer(epochs=args.epochs,lr=.02),explanation_type='model',
        node_mask_type=None,edge_mask_type='object',model_config=dict(mode='multiclass_classification',task_level='graph',return_type='raw'))
    out=[];max_error=0.
    for row,target,sid,st in candidates(ds,args.cases):
        x=torch.tensor(ds['state'][row]).float().unsqueeze(1)
        kwargs={}
        if args.history:
            context=[int(ds['move'][k]) if k>=0 and int(ds['solve_id'][k])==sid else 27 for k in (row-2,row-1)]
            kwargs={'history':torch.tensor([context])}
        with torch.no_grad():
            a=dense(x.long().reshape(1,54),**kwargs)[0]; b=model(x,edge,etype,**kwargs)
            error=float((a-b).abs().max());max_error=max(max_error,error)
            assert error<1e-4,(sid,error)
        exp=explainer(x=x,edge_index=edge,edge_type=etype,**kwargs)
        mask=exp.edge_mask.detach().numpy();ep=edge.numpy()
        hit=np.isin(ep[0],target)|np.isin(ep[1],target)
        choose=np.argsort(mask)[-22:]
        out.append({'row':row,'solve_id':sid,'stage':st,'predicted_move':int(a.argmax(1)),'human_move':int(ds['move'][row]),
                    'target_slots':list(map(int,target)),'top_10pct_hit':float(hit[choose].mean()),
                    'uniform_edge_hit':float(hit.mean()),'weighted_hit':float((mask*hit).sum()/mask.sum()),
                    'top_directed_edges':[[int(ep[0,i]),int(ep[1,i]),float(mask[i])] for i in choose[::-1]]})
    summary={'explainer':'PyG GNNExplainer, model-predicted move class','n':len(out),'mask_epochs':args.epochs,
        'max_dense_pyg_logit_error':max_error, 'cases':out}
    for k in ['top_10pct_hit','uniform_edge_hit','weighted_hit']:
        summary[k]=np.mean([r[k] for r in out]).item() if out else None
    if out:
        rng=np.random.default_rng(11);d=np.array([r['top_10pct_hit']-r['uniform_edge_hit'] for r in out])
        summary['mean_excess']=float(d.mean());summary['ci95_excess']=np.quantile(rng.choice(d,size=(4000,len(d))).mean(1),[.025,.975]).tolist()
    (args.out/('history_explanations.json' if args.history else 'explanations.json')).write_text(json.dumps(summary,indent=2))
    print({k:v for k,v in summary.items() if k!='cases'})
if __name__=='__main__':main()
