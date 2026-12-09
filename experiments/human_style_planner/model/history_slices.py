"""Report first action, F2L and directly observed rotation metrics on exactly the same rows."""
import json
from pathlib import Path
import numpy as np
import torch
from history_train import BASE,read,histories,predict
from history_policy import open_history_policy
def main():
    torch.set_num_threads(2);d=read(BASE.parent/'data'/'human_states.npz');h=histories(d)
    with np.load(BASE.parent/'data'/'human_states.npz') as f:origin=f['action_origin'];stage_origin=f['stage_origin']
    te=np.flatnonzero(d['split'].numpy()==2);r=d['remaining'][te].numpy();s=d['stage'][te].numpy();o=origin[te];so=stage_origin[te]
    groups={'first turn':h[te,1].numpy()==27,'first two turns':h[te,0].numpy()==27,'Cross':s==0,'F2L':(s>=1)&(s<=4),
           'OLL and PLL':s>=5,'annotated stage directly':so==0,'directly recorded rotation':o==1,'outer-turn representation of wide/slice':o==2,'rotation component of wide/slice':o==3}
    allres={}
    for name in ('history_graph','history_self','history_graph_long','history_self_long'):
        model=open_history_policy(BASE/'checkpoints'/(name+'.pt'))
        m,st,c=predict(model,d,h,te)
        outputs={name:m}
        if name=='history_graph':outputs['trigram']=model.prior[h[te,0],h[te,1]]
        for key,logits in outputs.items():
            yt=d['move'][te].long()
            allres[key]={group:{'n':int(ix.sum()),'top1':float((logits[ix].argmax(1)==yt[ix]).float().mean()),'top3':float((logits[ix].topk(3).indices==yt[ix,None]).any(1).float().mean())} for group,ix in groups.items() if ix.any()}
    (BASE/'history_slices.json').write_text(json.dumps(allres,indent=2))
if __name__=='__main__':main()
