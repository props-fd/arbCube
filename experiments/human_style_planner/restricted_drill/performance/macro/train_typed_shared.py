"""Compare the typed graph, its rewiring and the shared perceptron on a mixed-depth dataset."""
from pathlib import Path
import argparse
import train_macro
from typed import Typed
SharedOrGraph=train_macro.MacroNet
def model(kind,width):
    return Typed(kind,width) if kind.startswith('typed') else SharedOrGraph(kind,width)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--epochs',type=int,default=10);p.add_argument('--width',type=int,default=24)
    p.add_argument('--device',default='mps');p.add_argument('--models',nargs='+',default=['typed','shared','typed_rewired'])
    p.add_argument('--batch',type=int,default=512);p.add_argument('--seed',type=int,default=9831)
    p.set_defaults(limit=None)
    args=p.parse_args()
    train_macro.MacroNet=model
    train_macro.main(args)
