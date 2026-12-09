"""The 92 hand/cube inputs for the classical cube policy. Imports NumPy only."""
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'data'))
from cube_graph import SLOTS,NORMALS,face
position=np.array([p for p,n in SLOTS])
locations=sorted(set(map(tuple,position)))
sticker_ids=[np.flatnonzero((position==p).all(1)).tolist() for p in locations]
PIECES=np.array([p+[p[0]]*(3-len(p)) for p in sticker_ids])
EDGES=[];CORNER=[];PAIR_EDGE=[]
for n in NORMALS:
    edges=[i for i,p in enumerate(locations) if np.dot(p,n)==1 and len(sticker_ids[i])==2]
    corners=[i for i,p in enumerate(locations) if np.dot(p,n)==1 and len(sticker_ids[i])==3]
    EDGES.append(edges);CORNER.append(corners)
    PAIR_EDGE.append([locations.index(tuple(np.array(locations[i])-n)) for i in corners])
ADJ_A,ADJ_B=np.where(np.triu(face))
def features(states,context):
    blocks=[]
    for lo in range(0,len(states),4096):
        s=states[lo:lo+4096];c=s[:,4::9];h=context[lo:lo+4096]
        correct=s==c.repeat(9,axis=1)
        ok=correct[:,PIECES].all(2)
        neighbor=(s[:,ADJ_A]==s[:,ADJ_B]).reshape(len(s),6,12)
        blocks.append(np.concatenate((s,c,h,correct.reshape(-1,6,9).sum(2),neighbor.sum(2),
            ok[:,EDGES].sum(2),ok[:,CORNER].sum(2),(ok[:,CORNER]&ok[:,PAIR_EDGE]).sum(2)),1).astype(np.uint8))
    return np.vstack(blocks)
