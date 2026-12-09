"""Generate four-macro-move search trees using only component pattern databases."""
import argparse
import ctypes as C
import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent

def extractor(drill=None):
    drill = Path(drill or HERE.parent)
    sys.path.insert(0, str(drill))
    import prepare
    source = HERE / "macro.cpp"
    h = hashlib.sha256(source.read_bytes() + (drill / "restriction.cpp").read_bytes()).hexdigest()[:16]
    binary = Path(tempfile.gettempdir()) / f"arbcube-macros-{h}.so"
    if not binary.exists():
        subprocess.run(["c++", "-std=c++17", "-O3", "-fPIC", "-shared", "-I", str(drill),
                        str(source), "-o", str(binary)], check=True)
    lib = C.CDLL(str(binary))
    lib.init_macro.argtypes = [prepare.INT, prepare.INT]
    lib.macro_x.argtypes = [prepare.KEY,prepare.UINT,C.c_int,prepare.UINT]
    lib.init_macro(*prepare.transitions(drill.parent))
    def extract(boards,grammar):
        board = np.ascontiguousarray(boards,dtype="uint64")
        gram = np.ascontiguousarray(grammar,dtype="uint8")
        if board.shape != gram.shape or (gram > 3).any():
            raise ValueError("Expected one legal grammar per board")
        x = np.empty((len(board),240,2),np.uint8)
        lib.macro_x(board,gram,len(board),x)
        return x
    return extract

def main(drill, cache):
    cache.mkdir(parents=True, exist_ok=True)
    extract = extractor(drill)
    for split in ["validation","train","test"]:
        z=np.load(drill / "dataset" / (split+".npz"))
        boards=z["board"]
        grams=np.tile(np.arange(4,dtype="uint8"),len(boards))
        x=extract(np.repeat(boards,4),grams)
        original=z["x"].reshape(-1,6,7,2)
        for a in range(6):
            valid=original[:,a,0,0]!=255
            assert np.array_equal(x[valid,a],original[valid,a,0])
            for b in range(3):
                action=3*(1-a//3)+b
                valid=original[:,a,action+1,0]!=255
                assert np.array_equal(x[valid,6+3*a+b],original[valid,a,action+1])
        np.savez_compressed(cache/(split+".npz"),x=x,d=z["d"].ravel(),y=z["y"].reshape(-1,6),board=boards)
        print(split,len(x),flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--drill",type=Path,default=HERE.parent)
    parser.add_argument("--cache",type=Path,required=True)
    args=parser.parse_args()
    main(args.drill,args.cache)
