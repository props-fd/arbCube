"""Load a four-macro scorer on arbitrary visited cube positions."""
from pathlib import Path
import json

import numpy as np
import torch
from classical import classical,boosted
from train_macro import MacroNet
from features import extractor

class Policy:
    def __init__(self,drill,network_dir,baseline_dir=None,device="cpu"):
        self.extract=extractor(drill)
        self.network_dir=Path(network_dir)
        self.baseline_dir=Path(baseline_dir or network_dir)
        self.baselines=(json.loads((self.baseline_dir/"baseline.json").read_text())
                        if (self.baseline_dir/"baseline.json").exists() else {})
        self.nets={}
        self.device=device
        self.boost=None

    def __call__(self,kind,boards,grammar):
        return self.score(kind,self.extract(boards,grammar),grammar)

    def score(self,kind,x,grammar):
        grammar=np.asarray(grammar,dtype=np.int64)
        if kind=="classical":
            config=self.baselines["classical"]["validation"][1]
            return classical(x,grammar,config)
        if kind=="boosted":
            if self.boost is None:
                import joblib
                self.boost=joblib.load(self.baseline_dir/"boosted.joblib")
            return boosted(self.boost,x,grammar,self.baselines["boosted"]["chosen"][1])
        if kind not in self.nets:
            if kind.startswith('typed'):
                from typed import Typed
                net=Typed(kind,24).to(self.device)
            else:
                net=MacroNet(kind,24).to(self.device)
            net.load_state_dict(torch.load(self.network_dir/(kind+".pt"),map_location=self.device,weights_only=True))
            self.nets[kind]=net.eval()
        with torch.inference_mode():
            q,_=self.nets[kind](torch.as_tensor(x,device=self.device),torch.as_tensor(grammar,device=self.device))
            return q.cpu().numpy()
