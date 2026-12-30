"""Preserve original measurements when a rebuild changes only the launch comment."""
from pathlib import Path
import hashlib

def verify(log,src):
    lines=log.read_text().splitlines()
    body=src.read_bytes()
    digest=hashlib.sha256(body).hexdigest()
    if digest==lines[0].split()[0]:
        return
    # The s02-derived trials initially showed the parent's compile command.
    # Require both an exact reconstruction and a byte-identical fresh build.
    refreshed=log.parent.parent/'refreshed'/log.name
    new=refreshed.read_text().splitlines()
    assert new[0].split()[0]==digest and new[1:]==lines[1:],log
    original=body.replace(src.name.encode(),b's02.cu',1)
    assert hashlib.sha256(original).hexdigest()==lines[0].split()[0],log
