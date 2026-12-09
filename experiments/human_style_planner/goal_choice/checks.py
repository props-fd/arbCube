"""Check the 24 coordinate changes against independent sticker replay and goal predicates."""
import argparse
from pathlib import Path
import numpy as np
from goals import HERE,ROOT,TARGET,FRAMES,MAP,INV,GOAL,apply,states,from_moves,start_rows
from engine import LOCATION,TYPES,SLOTS
from cube import facts,FACES,parse

def main(lines):
    for r in lines:
        scramble=r['scramble_moves']
        s=states(scramble)
        board=apply(GOAL,scramble)
        for i,q in enumerate(FRAMES):
            np.testing.assert_array_equal(s[i],from_moves(INV[i,scramble]))
            b=apply(GOAL,INV[i,scramble])
            np.testing.assert_array_equal(b,np.argsort(GOAL[q][4::9])[board[q]])
            for j,(piece,slot) in enumerate(zip(TYPES,SLOTS)):
                wanted=GOAL[piece[slot]]
                which=np.flatnonzero(np.all(np.sort(b[piece],axis=1)==np.sort(wanted)[None,:],axis=1))
                assert len(which)==1
                at=piece[which[0],np.flatnonzero(b[piece[which[0]]]==wanted[0])[0]]
                assert LOCATION[j][at]==s[i,j]
            cross=FACES[GOAL[q][4::9][3]]
            for a in (0,4,7,12,17):
                rotated=apply(b,[a])
                actual=apply(board,[MAP[i,a]])
                np.testing.assert_array_equal(rotated,np.argsort(GOAL[q][4::9])[actual[q]])
            if np.all(board[q[TARGET]]==GOAL[q[TARGET]]):
                assert facts(board,cross)[0] and any(facts(board,cross)[1])
    print(f'Verified all 24 frames on {len(lines)} starts, including current positions, orientation, and 5 proposed turns.')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--starts',type=int,default=36)
    a=p.parse_args(); main(start_rows(ROOT/'data/wca_benchmark.jsonl')[:a.starts])
