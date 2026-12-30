from pathlib import Path

s = Path("empty/timed.cu").read_text()
for before, after in [
    (
        "  std::vector<int> sizes=",
        """  const int pad[]={0,1,2,3,4,8,16,32};
  if(mode!='B' && (mode<'a' || mode>'h')) return 31;
  const int delta=64+(mode=='B'?0:pad[mode-'a']);
  std::vector<int> sizes=""",
    ),
    ('"FSMRTP"', '"FSMRTPabcdefgh"'),
    ('"FSMRTPUYKQVNWAO"', '"FSMRTPUYKQVNWAOabcdefgh"'),
    ("mode=='P'?i:", "mode!='B'?i:"),
    ("out(expected.size()+32", "out(2112*rows+192"),
    ("buffer+16,stride", "buffer+delta,stride"),
    (
        "auto run=[&](int i,int phase=0){return ops[i](p,rows,prop.multiProcessorCount,phase);};",
        """if ((uintptr_t(buffer) & 255u) || ops.size()!=6) return 32;
  std::vector<int> pitch;
  for (int i=0; i<6; ++i) {
    const auto tag = strchr(names[i],'p');
    if(!tag || tag[1]<'0' || tag[1]>'2') return 33;
    pitch.push_back(2048+32*(tag[1]-'0'));
    if(i>=2 && ops[i]!=ops[i-2]) return 34;
  }
  auto run=[&](int i,int phase=0){
    auto v=p;
    v.topk=pitch[i];
    return ops[i](v,rows,prop.multiProcessorCount,phase);
  };""",
    ),
    (
        "int want=j<16||j>=int(out.size())-16?int(0xa5a5a5a5):expected[j-16];",
        """const auto row=(j-delta)/pitch[i], col=(j-delta)%pitch[i];
      int want=j<delta||row>=rows||col>=2048?int(0xa5a5a5a5):expected[row*2048+col];""",
    ),
    ("mode,j-16,out[j]", "mode,j-delta,out[j]"),
]:
    assert s.count(before) == (2 if before == '"FSMRTP"' else 1), before
    s = s.replace(before, after)
Path("offset/pitch.cu").write_text(s)
