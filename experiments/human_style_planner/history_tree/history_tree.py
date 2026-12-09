"""Deploy validation-calibrated five-board tree scores with either classical or learned history."""
import json
import os
from pathlib import Path
import struct
import subprocess
import sys

import numpy as np


def normalize(scores):
    return scores - np.logaddexp.reduce(scores,axis=1)[:,None]


class HistoryTreePolicy:
    """Each row uses the current board and up to ten past actions in chronological order."""
    def __init__(self,root,output,arm="tree_context"):
        self.root, self.output, self.arm = Path(root).resolve(), Path(output).resolve(), arm
        if arm not in ("tree","tree_counts","tree_context"):
            raise ValueError("Expected tree, tree_counts or tree_context")
        sys.path.insert(0,str(self.root/"temporal_policy"))
        from context_policy import ContextPolicy
        self.parent = None if arm=="tree" else ContextPolicy(self.root,self.root/"temporal_policy/results",arm=arm)
        self.scale = json.loads((self.output/"calibration.json").read_text())[arm]["scale"]
        env=os.environ.copy()
        if env.get("TWISTY_XGBOOST_PATH"):
            env["PYTHONPATH"]=os.pathsep.join(filter(None,(env["TWISTY_XGBOOST_PATH"],env.get("PYTHONPATH"))))
        self.worker=subprocess.Popen([sys.executable,"-B","-u",str(Path(__file__).with_name("worker.py")),
                                    "--root",str(self.root),"--output",str(self.output),"--serve"],
                                    stdout=subprocess.PIPE,stdin=subprocess.PIPE,env=env)
        if self.worker.stdout.readline()!=b"READY\n":
            self.close()
            raise RuntimeError("History tree worker did not initialize")

    def predict(self,states,previous):
        from context_policy import prepare
        boards=np.asarray(states)
        if boards.ndim!=2 or boards.shape[1]!=54 or (boards.size and (boards.min()<0 or boards.max()>5)):
            raise ValueError("Expected a batch of held-view 54-color boards")
        history=prepare(previous,len(boards)).astype("uint8")
        result=[]
        for start in range(0,len(boards),2048):
            b=boards[start:start+2048].astype("uint8",copy=False)
            h=history[start:start+len(b)]
            self.worker.stdin.write(struct.pack("<I",len(b))+b.tobytes()+h.tobytes())
            self.worker.stdin.flush()
            raw=self.worker.stdout.read(54*4*len(b))
            if len(raw)!=54*4*len(b):
                raise RuntimeError("Truncated worker response")
            base,new=np.split(np.frombuffer(raw,"<f4").reshape(len(b),54),2,axis=1)
            p=base if self.parent is None else self.parent.predict(b,h)
            result.append(normalize(p + self.scale*(new-base)))
        return np.concatenate(result) if result else np.empty((0,27),dtype="float32")

    def close(self):
        if self.parent is not None:
            self.parent.close()
        w=getattr(self,"worker",None)
        if w is not None and w.poll() is None:
            w.stdin.write(struct.pack("<I",0)); w.stdin.flush()
            w.stdin.close(); w.stdout.close(); w.wait()

