import time
from pathlib import Path
from zipfile import ZipFile,BadZipFile
path=Path(__file__).resolve().parent.parent/'data'
for waited in range(800):
 try:
    for name in ('synthetic_states.npz','human_states.npz'):
        with ZipFile(path/name) as f: assert 'state.npy' in f.namelist()
    break
 except (FileNotFoundError,BadZipFile):
    time.sleep(1)
else:raise TimeoutError('Scoped arrays unavailable')
