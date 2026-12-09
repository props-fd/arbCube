"""Build inference-only component tables and board transitions for live cube coaching."""
import ctypes as C
import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile

def inference_bank(drill):
    sys.path.insert(0,str(drill))
    from prepare import transitions, INT, KEY, UINT
    source=drill/'restriction.cpp'
    sha=hashlib.sha256(source.read_bytes()).hexdigest()[:15]
    folder=Path(tempfile.gettempdir())/('arb-coach-inference-'+sha)
    folder.mkdir(exist_ok=True)
    binary=folder/'rules.so'
    if not binary.exists():
        with tempfile.TemporaryDirectory(dir=folder) as td:
            product=Path(td)/'rules.so'
            subprocess.run(['c++','-std=c++17','-shared','-fPIC','-O3',str(source),'-o',str(product)],check=True)
            product.replace(binary)
    bank=C.CDLL(str(binary))
    bank.setup_rules.argtypes=[INT,INT,C.c_int]
    tr,home=transitions(drill.parent)
    # Radius zero retains just the solved entry in the full-board table. The
    # original setup still builds the two component pattern tables for every rule.
    bank.setup_rules(tr,home,0)
    bank.visited_observations.argtypes=[KEY,UINT,C.c_int,UINT]
    bank.successors.argtypes=[KEY,C.c_int,KEY]
    bank.next_board.argtypes=[C.c_uint64,C.c_int]
    bank.next_board.restype=C.c_uint64
    goal=sum(int(v)<<(5*j) for j,v in enumerate(home))
    return bank,goal
