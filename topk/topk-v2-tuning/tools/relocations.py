"""Check linked code against the exact s_getpc + s_add + s_addc sequence in these builds."""
import sys,hashlib,struct
from pathlib import Path
rows=[s.split() for s in Path(sys.argv[1]).read_text().splitlines()]
reference=None
for name,digest,arch,stage,offset,addr,size,sha in rows:
    if stage!='ragged':continue
    data=Path(name+'.so').read_bytes()
    assert hashlib.sha256(data).hexdigest()==digest
    code=data[int(offset):int(offset)+int(size)]
    assert hashlib.sha256(code).hexdigest()==sha
    original=list(struct.unpack('<'+str(len(code)//4)+'I',code))
    marked=[]
    words=original.copy()
    for i in range(2,len(words)-2):
        if words[i-2:i]==[0xbe881c00,0x8008ff08] and words[i+1:i+3]==[0x8209ff09,0xffffffff]:
            words[i]=(original[i]+int(addr)+4*(i-1))&0xffffffff
            marked.append((i,words[i]))
    assert len(marked)==10
    if reference is None: reference=words
    assert reference==words
    normalized=struct.pack('<'+str(len(words))+'I',*words)
    print(name,sha,addr,hashlib.sha256(normalized).hexdigest(),*('%d:%d'%pair for pair in marked))
