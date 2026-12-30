"""Reproduce card 6's boundary inputs and checks with a different device and library list."""
from pathlib import Path
import hashlib
path=Path('../topk-v2-select/cross/tools/probe_edge.py')
assert hashlib.sha256(path.read_bytes()).hexdigest()=='b9fda0e2d085a4a5f48b39143e8b4f4c9f86ee9873a86fe9efafbfab703783fb'
src=path.read_text()
original='("bn1", "f01", "f02", "f03", "bn4")'
assert src.count(original)==1 and src.count('pci_bus_id=192,')==1
print(src.replace(original,'("bn4","bs3","by0","by1","by2","by3","by4","by5","by6")')
      .replace('pci_bus_id=192,','pci_bus_id=134,'))
