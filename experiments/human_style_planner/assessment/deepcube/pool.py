import argparse,json
from collections import defaultdict
from pathlib import Path

def main():
    p=argparse.ArgumentParser(description='Assemble length- and source-labelled DeepCubeA candidate pools.')
    p.add_argument('output',type=Path);p.add_argument('attempts',nargs='+',type=Path)
    a=p.parse_args();group=defaultdict(dict)
    for file in a.attempts:
        for r in map(json.loads,file.read_text().splitlines()):group[r['id']][file.name]=r
    out=[]
    for key,variations in group.items():
        seen=set();candidates=[];total=0
        for source,r in variations.items():
            total+=r['seconds']
            if r['moves'] is not None and tuple(r['moves']) not in seen:
                seen.add(tuple(r['moves']));candidates.append(dict(moves=r['moves'],time_s=r['seconds'],source=source))
        out.append(dict(id=key,candidates=candidates,total_generation_s=total,
                        seconds=total,attempts=len(variations)))
    a.output.write_text(''.join(json.dumps(r)+'\n' for r in out))
    print(len(out),sum(bool(r['candidates']) for r in out),flush=True)
if __name__=='__main__':main()
