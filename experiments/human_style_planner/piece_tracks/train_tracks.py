"""Train physical and permuted temporal piece links on Apple's Metal GPU."""
import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from track_policy import LAGS, MISSING, PieceTracks, TrackNetwork


def load_dataset(root):
    sys.path.insert(0, str(root/"temporal_policy"))
    from run import histories
    with np.load(root/"data/human_states.npz") as ds:
        states, moves, stage, solve, split = (ds[k] for k in ("state","move","stage","solve_id","split"))
    h, pos = histories(moves,solve)
    return states, moves, stage, solve, split, h, pos


def make_tracks(geo, states, h, pos):
    # Streaming encoder replay is checked against the independent stored trajectories.
    pose = np.concatenate([geo.pose(states[i:i+4096]) for i in range(0,len(states),4096)])
    tracks = np.full((len(states),20,LAGS+1),MISSING,dtype=np.uint8)
    for lag in range(LAGS+1):
        ix = np.flatnonzero(pos>=lag)
        tracks[ix,:,lag] = pose[ix-lag]
    probe = np.arange(0,len(h),97)
    np.testing.assert_array_equal(geo.encode(states[probe],h[probe]),tracks[probe])
    return tracks,len(probe)


@torch.inference_mode()
def predict(net, data, ids, batch):
    tracks,h,centers,prior,y,phase = data
    net.eval()
    out = []
    for block in ids.split(batch):
        logits,_ = net(tracks[block], h[block], centers[block], prior[h[block,-2].long(),h[block,-1].long()])
        out.append(logits.log_softmax(1).cpu().numpy())
    return np.concatenate(out)


def state_cpu(model):
    return {name:v.detach().cpu() for name,v in model.state_dict().items()}


def fit(arm, geom, data, train, val, args):
    gpu = "mps"
    torch.manual_seed(args.seed)
    torch.mps.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    net = TrackNetwork(geom.pairs,rewired=arm=="rewired").to(gpu)
    opt = torch.optim.AdamW(net.parameters(),lr=.0014,weight_decay=.016)
    tracks,h,centers,prior,y,phase = data
    val_ids = torch.as_tensor(val,device=gpu)
    val_y = y[val_ids].cpu().numpy()
    path = args.output/(arm+".pt")
    best = None
    rows = []
    nsteps = 0
    t = time.perf_counter()
    probe = net.next_move.weight.detach().cpu().clone()
    peak = 0
    for epoch in range(1,args.epochs+1):
        net.train()
        shuffled = torch.tensor(rng.permutation(train),device=gpu)
        for block in shuffled.split(args.batch):
            logit,p = net(tracks[block],h[block],centers[block],prior[h[block,-2].long(),h[block,-1].long()])
            loss = F.cross_entropy(logit,y[block]) + .12*F.cross_entropy(p,phase[block])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            nsteps += 1
            if nsteps==1:
                torch.mps.synchronize()
                assert logit.device.type==loss.device.type==net.next_move.weight.grad.device.type=="mps"
                update = float((probe-net.next_move.weight.detach().cpu()).abs().max())
                assert update > 0
                gpu_proof = dict(logit_device=str(logit.device), loss_device=str(loss.device),
                             parameter_device=str(net.next_move.weight.device), gradient_device=str(net.next_move.weight.grad.device),
                             optimizer_moment_device=str(opt.state[net.next_move.weight]["exp_avg"].device),
                             first_optimizer_max_abs_parameter_update=update)
                print(arm, "verified MPS step",gpu_proof, flush=True)
        pred = predict(net,data,val_ids,args.batch)
        nll = float(-pred[np.arange(len(val)),val_y].mean())
        top1 = float((pred.argmax(1)==val_y).mean())
        rows.append(dict(epoch=epoch, validation_nll=nll,validation_top1=top1))
        peak = max(peak,torch.mps.driver_allocated_memory())
        if best is None or nll < best[0]:
            best = (nll,epoch)
            torch.save(state_cpu(net),path)
        if epoch in [max(2,round(args.epochs*.55)), max(3,round(args.epochs*.83))]:
            for g in opt.param_groups:
                g["lr"] *= .45
        print(arm,epoch,round(nll,5),round(top1,5),round(time.perf_counter()-t,2),flush=True)
    return dict(best_epoch=best[1],epochs=rows,seed=args.seed,steps=nsteps,train_rows=len(train),
                presentations=len(train)*args.epochs,device_verification=gpu_proof,seconds=time.perf_counter()-t,
                observed_driver_allocated_bytes=peak,trainable_parameters=sum(v.numel() for v in net.parameters()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--batch",type=int,default=1024)
    parser.add_argument("--epochs",type=int,default=12)
    parser.add_argument("--seed",type=int,default=20261208)
    parser.add_argument("--arm",choices=("physical","rewired","both"),default="both")
    args=parser.parse_args()
    args.root=args.root.resolve()
    args.output.mkdir(exist_ok=True,parents=True)
    if not torch.backends.mps.is_available() or os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK")=="1":
        raise RuntimeError("Requires available Metal GPU and disabled CPU operator fallback.")
    torch.set_num_threads(1)
    s,y,st,sid,split,h,pos=load_dataset(args.root)
    geo=PieceTracks(args.root)
    tr,n=make_tracks(geo,s,h,pos)
    prior=np.load(args.root/"model/checkpoints/boosted_prior.npy")
    train=np.flatnonzero(split==0)
    val=np.random.default_rng(9781).choice(np.flatnonzero(split==1),16384,replace=False)
    tensor=lambda a: torch.as_tensor(np.ascontiguousarray(a),device="mps")
    data=(tensor(tr),tensor(h[:,-LAGS:].astype("uint8")),tensor(s[:,4::9]),tensor(prior),tensor(y.astype("int64")),tensor(st.astype("int64")))
    del tr
    print("Prepared",len(train),"train rows and",n,"independent four-step track checks",flush=True)
    import subprocess
    chip=subprocess.check_output(["sysctl","-n","machdep.cpu.brand_string"],text=True).strip()
    for arm in (("physical","rewired") if args.arm=="both" else (args.arm,)):
        rec=fit(arm,geo,data,train,val,args)
        rec.update(chip=chip,os=platform.platform(),torch_version=torch.__version__,backend="MPS",batch=args.batch,
                   track_replay_checks=n,validation_selection_seed=9781)
        (args.output/(arm+"_fit.json")).write_text(json.dumps(rec,indent=2)+"\n")


if __name__=="__main__":
    main()

