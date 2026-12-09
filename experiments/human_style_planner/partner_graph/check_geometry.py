"""Independently check color-set overlap and report how often true partners are separated."""
from argparse import ArgumentParser
import json
from pathlib import Path
import numpy as np
from dynamic_policy import PieceEncoder


def audit(root):
    geom=PieceEncoder(root)
    with np.load(root/"data/human_states.npz") as data:
        split=data["split"]
        sample=np.flatnonzero(split==2)[::101]
        boards=data["state"][sample]
    loc, _=geom.parts(boards)
    centers=boards[:,4::9]
    colors=np.take_along_axis(centers.argsort(1),boards,axis=1)[:,geom.groups]
    out={}
    for name,pairs in (("physical",geom.pairs),("false_partners",geom.false_pairs)):
        cube=np.arange(len(boards))[:,None]
        corner,edge=pairs.T
        a=colors[cube,loc[:,corner]]
        b=colors[cube,loc[:,edge],:2]
        common=((a[:,:,:,None]==b[:,:,None,:]).any(axis=2)).sum(axis=2)
        expected=common==2
        assert expected.all() if name=="physical" else not expected.any()
        manhattan=np.abs(geom.coords[loc[:,corner]]-geom.coords[loc[:,edge]]).sum(axis=2)
        out[name]={"n_pairs":int(common.size),"sharing_both_edge_colors":int(expected.sum()),
                   "currently_separated":int((manhattan!=1).sum()),
                   "currently_adjacent":int((manhattan==1).sum())}
    return {"sampled_held_out_boards":len(boards),"stride":101,"relations":out}


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--root",required=True,type=Path)
    p.add_argument("--output",required=True,type=Path)
    args=p.parse_args()
    report=audit(args.root)
    args.output.write_text(json.dumps(report,indent=2)+"\n")
    print(report)
