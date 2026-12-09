"""Publish a compressed solve tape only after all rows are written and replayed."""
from contextlib import contextmanager
import gzip
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import uuid4
@contextmanager
def writing(path):
    path=Path(path)
    tmp=path.with_name('.'+path.name+'.'+uuid4().hex)
    try:
        with gzip.open(tmp,'wt') as f:yield f
        os.replace(tmp,path)
    finally:
        tmp.unlink(missing_ok=True)
