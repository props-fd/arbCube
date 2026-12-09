"""Train and evaluate physical and false color partners with paired training seeds/order."""
import argparse
import gzip
import json
from pathlib import Path
import sys
import numpy as np
import torch
from torch.nn import functional as F
from dynamic_policy import DynamicPolicy, PartnerMessages, PieceEncoder

SEED = 4021


def compute_base(root, s, h, geom):
    from history_policy import open_history_policy
    model = open_history_policy(root/"model/checkpoints/cubie_graph.pt")
    base, stage, location, color = [],[],[],[]
    with torch.inference_mode():
        for lo in range(0,len(s),512):
            input_state = s[lo:lo+512]
            move,phase,_ = model(torch.as_tensor(input_state),h[lo:lo+512])
            base.append(move); stage.append(phase.softmax(1))
            loc, col = geom.parts(input_state)
            location.append(loc); color.append(col)
    return torch.cat(base),torch.cat(stage),torch.from_numpy(np.concatenate(location)),torch.from_numpy(np.concatenate(color))


@torch.inference_mode()
def predict(net, tab, ids):
    base, stage, loc, col, h = tab
    net.eval()
    return torch.cat([(base[ix]+net(loc[ix],col[ix],h[ix],stage[ix])).log_softmax(1)
                      for ix in torch.as_tensor(ids).split(512)])


def train(arm, geom, tab, y, train_ix, val_ix, outdir, epochs):
    torch.manual_seed(SEED)
    net = PartnerMessages(geom, rewired=(arm=="false_partners"))
    opt = torch.optim.AdamW(net.parameters(), lr=.0014, weight_decay=.012)
    rng = np.random.default_rng(SEED)
    base, stage, loc, col, h = tab
    val_y = y[val_ix].long()
    best = float(F.cross_entropy(base[val_ix],val_y))
    best_epoch = 0
    curve = [best]
    path = outdir/(arm+".pt")
    torch.save(net.state_dict(),path)
    for epoch in range(epochs):
        net.train()
        for ix in torch.as_tensor(rng.permutation(train_ix)).split(768):
            logits = base[ix]+net(loc[ix],col[ix],h[ix],stage[ix])
            loss = F.cross_entropy(logits,y[ix].long())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),2.)
            opt.step()
        pred = predict(net,tab,val_ix)
        nll = float(F.nll_loss(pred,val_y))
        curve.append(nll)
        if nll < best:
            best,best_epoch = nll,epoch+1
            torch.save(net.state_dict(),path)
        if epoch+1 in [4,6]:
            for group in opt.param_groups:
                group["lr"] *= .55
        print(arm,epoch+1,round(nll,5),flush=True)
    net.load_state_dict(torch.load(path, weights_only=True))
    return net,dict(selected_epoch=best_epoch,validation_nll=curve,branch_parameters=sum(p.numel() for p in net.parameters()),
                    training_presentations=len(train_ix)*epochs)


def evaluate(root,original_data,y_np,include,arms):
    from cubie_audit import rotation_keys
    s,origin,solve,train_ix,test_ix = original_data
    keys=rotation_keys(s[np.r_[train_ix,test_ix]])
    seen=set(keys[:len(train_ix)])
    novel=np.fromiter((k not in seen for k in keys[len(train_ix):]),bool,len(test_ix))
    with gzip.open(root/"data/human_trajectories.jsonl.gz","rt") as f:
        athlete={x["row_id"]:x["athlete"] for x in map(json.loads,f)}
    names,idx=np.unique([athlete[k] for k in solve[test_ix]],return_inverse=True)
    weights=np.random.default_rng(288).multinomial(len(names),np.full(len(names),1./len(names)),size=8000)
    y=y_np[test_ix]
    masks={"all":np.ones(len(y),bool),"direct_face_turn":origin[test_ix]==0,"rotation_novel":novel,
           "rotation_novel_direct_face_turn":novel & (origin[test_ix]==0)}
    for code,name in [(0,"cross"),(5,"orientation"),(6,"permutation")]:
        masks[name] = include==code
    masks["pairs"]=(include>=1)&(include<=4)
    rec={}
    for name,mask in masks.items():
        a=idx[mask]
        n=np.bincount(a,minlength=len(names))
        bins=weights@n
        hit=bins>0
        block=rec[name]={"n":int(mask.sum()),"athletes":int((n>0).sum()),"solves":int(len(np.unique(solve[test_ix[mask]]))),
                         "metrics":{},"physical_minus_control":{}}
        obs={}
        for arm,full in arms.items():
            pp=full[mask]; yy=y[mask]
            top1=(pp.argmax(1)==yy).astype(float)
            nll=-pp[np.arange(len(yy)),yy].astype(float)
            top3=(np.argpartition(pp,-3,axis=1)[:,-3:]==yy[:,None]).any(axis=1).astype(float)
            block["metrics"][arm]={"top1":float(top1.mean()),"nll":float(nll.mean()),"top3":float(top3.mean())}
            obs[arm]={"top1":top1,"nll":nll}
        for arm in arms:
            if arm=="physical":
                continue
            ci=block["physical_minus_control"][arm]={}
            for metric in ["top1","nll"]:
                delta=obs["physical"][metric]-obs[arm][metric]
                per_person=np.bincount(a,delta,minlength=len(names))
                ci[metric]=[float(delta.mean()),*np.quantile((weights[hit]@per_person)/bins[hit],[.025,.975]).tolist()]
    return rec


def main(args):
    root=args.root.resolve()
    out=args.output.resolve()
    out.mkdir(parents=True,exist_ok=True)
    sys.path.insert(0,str(root/"model"))
    from history_train import histories
    from boosted_policy import BoostedPolicy
    torch.set_num_threads(2)
    with np.load(root/"data/human_states.npz") as raw:
        s,y,sid,split,origin,stage=(raw[k] for k in ("state","move","solve_id","split","action_origin","stage"))
    torch_y=torch.from_numpy(y)
    hist=histories({"move":torch_y,"solve_id":torch.from_numpy(sid)})
    train_ix,val_ix,test_ix=(np.flatnonzero(split==k) for k in (0,1,2))
    val_ix=np.sort(np.random.default_rng(107).choice(val_ix,16384,replace=False))
    geometry=PieceEncoder(root)
    base,phase,loc,col=compute_base(root,s,hist,geometry)
    tab=(base,phase,loc,col,hist)
    print("prepared",len(train_ix),len(val_ix),flush=True)
    arms={"original":base[test_ix].log_softmax(1).numpy()}
    training={}
    for arm in ("physical","false_partners"):
        net,training[arm]=train(arm,geometry,tab,torch_y,train_ix,val_ix,out,args.epochs)
        arms[arm]=predict(net,tab,test_ix).numpy()
        check=np.random.default_rng(SEED).choice(len(test_ix),size=128,replace=False)
        deployed=DynamicPolicy(root,out,arm).predict(s[test_ix[check]],hist[test_ix[check]].numpy())
        np.testing.assert_allclose(deployed, arms[arm][check], atol=3e-5)
    with BoostedPolicy(root/"model/checkpoints",sys.executable,"cubie") as tree:
        arms["tree"]=np.concatenate([tree.predict(s[ix],hist[ix].numpy())[0] for ix in np.array_split(test_ix,100)])
    results=evaluate(root,(s,origin,sid,train_ix,test_ix),y,stage[test_ix],arms)
    rec={"seed":SEED,"training":training,"train_rows":len(train_ix),"validation_sample":len(val_ix),
         "target":"Next reported human action; base is frozen seed-737 physical graph for both arms.",
         "protocol":"Single training seed per arm, identical minibatches, initialization and architecture. Checkpoints include zero residual and minimize validation NLL. Athlete-cluster bootstrap 8000 draws, seed 288. NLL difference is physical minus control.",
         "metrics":results}
    (out/"metrics.json").write_text(json.dumps(rec,indent=2)+"\n")
    print(json.dumps(results["all"],indent=1),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--epochs",type=int,default=7)
    main(parser.parse_args())
