"""One physical device image with six host-selected grid sizes."""

from pathlib import Path

src = Path("../src")


def replace(s, a, b):
    assert s.count(a) == 1, a
    return s.replace(a, b)


s = (src / "g36.cu").read_text()
s = replace(
    s,
    "  p.capacity = std::min(rows,cu);\n  unsigned blocks = std::min(rows,6u*cu);",
    """  // Experimental host ABI only. High bits encode the grid. Keep queue capacity fixed.
  const unsigned requested=cu>>16;
  cu&=65535;
  p.capacity = std::min(rows,cu);
  unsigned blocks = requested ? std::min(rows,requested) : rows;""",
)
s = s.replace("g36.cu", "g37.cu").replace(
    "g36 | ci0 at most 6 repair blocks per CU with shared-memory reuse barrier",
    "g37 | g36 host-only selectable repair grid",
)
(src / "g37.cu").write_text(s)
host = Path("../empty/data/timed.cu").read_text()
host = replace(
    host,
    "    auto h=dlopen(argv[i],RTLD_NOW|RTLD_LOCAL);",
    """    auto h=dlopen("./g37.so",RTLD_NOW|RTLD_LOCAL);""",
)
host = replace(
    host,
    "  auto run=[&](int i,int phase=0){return ops[i](p,rows,prop.multiProcessorCount,phase);};",
    """  if(ops.size()!=6||prop.multiProcessorCount!=72) return 30;
  std::vector<unsigned> grid;
  for (int i=0;i<6;i++) {
    unsigned n=0;
    if (ops[i]!=ops[0] || sscanf(names[i],"./b%u.so",&n)!=1 || !n || (mode!='B' && n>unsigned(rows))) return 31;
    grid.push_back(n);
  }
  auto run=[&](int i,int phase=0){return ops[i](p,rows,prop.multiProcessorCount|(grid[i]<<16),phase);};""",
)
Path("grid.cu").write_text(host)
