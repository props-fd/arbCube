"""Deterministically select one unused official scramble per competition."""
import argparse
import csv
import gzip
import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / 'data'))
from cube_graph import GOAL, LABELS, apply, statekey

SEED = 'cs224w-human-plans-confirmatory-v2'


def json_rows(path):
    with (gzip.open(path, 'rt') if path.suffix == '.gz' else path.open()) as source:
        yield from map(json.loads, source)


def digest(value):
    return hashlib.sha256(f'{SEED}|{value}'.encode()).digest()


def name_key(name):
    return ''.join(letter for letter in (name or '').casefold() if letter.isalnum())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('export', type=Path)
    args = parser.parse_args()
    with args.export.open('rb') as stream:
        export_digest = hashlib.sha256()
        for block in iter(lambda: stream.read(2**20), b''):
            export_digest.update(block)
    source_manifest = json.loads((ROOT/'data/public_source_manifest.json').read_text())
    assert export_digest.hexdigest() == source_manifest['wca_sha256']
    banned_competitions = set()
    banned_names = set()
    banned_states = set()
    for filename in ('data/archive_identity_and_scrambles.jsonl.gz', 'data/human_trajectories.jsonl.gz',
                     'data/wca_pretraining.jsonl', 'data/wca_benchmark.jsonl',
                     'assessment/human_development.jsonl','assessment/human_benchmark.jsonl'):
        for row in json_rows(ROOT/filename):
            if row.get('competition_id'):
                banned_competitions.add(row['competition_id'])
                banned_names.add(name_key(row['competition_id']))
            if row.get('comp_wca_id'):
                banned_competitions.add(row['comp_wca_id'])
            if row.get('competition'):
                banned_names.add(name_key(row['competition']))
            banned_states.add(statekey(apply(GOAL, row['scramble_moves'])))
    forbidden_state_count = len(banned_states)
    move_ids = {token:i for i, token in enumerate(LABELS[:18])}
    with zipfile.ZipFile(args.export) as z:
        with z.open('WCA_export_competitions.tsv') as f:
            competitions = {r['id']: r for r in csv.DictReader(io.TextIOWrapper(f), delimiter='\t')
                            if r['cancelled'] == '0' and r['id'] not in banned_competitions
                            and name_key(r['id']) not in banned_names and name_key(r['name']) not in banned_names}
        candidates = {}
        with z.open('WCA_export_scrambles.tsv') as f:
            next(f)
            for raw in f:
                if b'\t333\t' not in raw:
                    continue
                scramble, ident, comp, event, group, extra, round_id, num = raw.decode().rstrip('\r\n').split('\t')
                if event != '333' or extra != '0' or comp not in competitions:
                    continue
                if any(m not in move_ids for m in scramble.split()) or not scramble.strip():
                    continue
                rank = digest('row|' + ident)
                old = candidates.get(comp)
                if old is None or rank < old[0]:
                    candidates[comp] = (rank, dict(id='wca-'+ident, competition_id=comp,
                                                round_type_id=round_id, group_id=group, scramble_num=num,
                                                scramble=scramble, scramble_moves=[move_ids[m] for m in scramble.split()]))
    accepted = []
    for comp in sorted(candidates, key=lambda c:digest('competition|' + c)):
        row = candidates[comp][1]
        key = statekey(apply(GOAL, row['scramble_moves']))
        if key in banned_states:
            continue
        banned_states.add(key)
        accepted.append({**row, 'year':int(competitions[comp]['year']), 'country':competitions[comp]['country_id']})
        if len(accepted) == 480:
            break
    assert len(accepted) == len({r['competition_id'] for r in accepted}) == 480
    contents = ''.join(json.dumps(r, sort_keys=True, separators=(',', ':'))+'\n' for r in accepted)
    (HERE/'manifest.jsonl').write_text(contents)
    meta = dict(seed=SEED, n=len(accepted), eligible_competitions=len(candidates),
                previous_start_orbits=forbidden_state_count, sha256=hashlib.sha256(contents.encode()).hexdigest(),
                wca_sha256=export_digest.hexdigest(),countries=len({r['country'] for r in accepted}),
                years=[min(r['year'] for r in accepted),max(r['year'] for r in accepted)])
    (HERE/'manifest_metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(meta)


if __name__ == '__main__':
    main()
