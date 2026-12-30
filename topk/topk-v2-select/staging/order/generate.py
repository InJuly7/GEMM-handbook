"""From staging/order/. Only change block order in the full-scan repair kernel."""

from pathlib import Path

base = Path("../src/g12.cu").read_text()
a = "    const int32_t row = scan ? static_cast<int32_t>(i) : params.overflow[1 + i];"
assert base.count(a) == 1
for name, power in (("g15", 0), ("g16", 1), ("g17", 4)):
    if power:
        layout = f"""    // Transpose a ragged table with {1 << power} columns. A final partial
    // row contributes one extra item to each of the first rem columns.
    const auto col=i&{(1 << power) - 1}u;
    const auto mapped=col*(rows>>{power})+min(col,rows&{(1 << power) - 1}u)+(i>>{power});"""
    else:
        layout = """    const auto mapped=rows-1-i;"""
    x = base.replace(a, layout + "\n" + a.replace("(i)", "(mapped)"))
    lines = x.splitlines()
    lines[0] = lines[0].replace("g12", name)
    lines[2] = (
        "// "
        + name
        + " | g12 scan repair "
        + (f"{1 << power}-column transpose" if power else "reverse")
    )
    Path(f"../src/{name}.cu").write_text("\n".join(lines) + "\n")

host = Path("../../cross/src/ak2.cu").read_text()
a = host.index("  std::vector<int> sizes=", host.index("int main("))
b = host.index("  hipDeviceProp_t prop", a)
host = (
    host[:a]
    + """  constexpr int rows=432,width=32768,stride=32788;
  char path[32]; snprintf(path,sizeof(path),"input-%c.bin",mode);
  auto *file=fopen(path,"rb");
  if (!file) return 71;
"""
    + host[b:]
)
a = host.index("  for(int r=0;r<rows;r++){", host.index("int main("))
b = host.index("  auto buffer=upload", a)
host = (
    host[:a]
    + """  std::vector<bool> visited(rows);
  for(int r=0;r<rows;r++){
    int id;
    if(fread(&id,sizeof(int),1,file)!=1 || id<0 || id>=rows || visited[id])return 72;
    visited[id]=true;
    len[r]=width;start[r]=id%8;off[r]=start[r]%2?0:2147483647-width+1;
    auto row=scores.data()+size_t(r)*stride;
    auto x=row+start[r];
    std::fill(row,x,INFINITY);
    std::fill(x+width,row+stride,INFINITY);
    if(fread(x,sizeof(float),8192,file)!=8192)return 73;
    x[width-1]=INFINITY;
    if(fread(expected.data()+r*2048,sizeof(int),2048,file)!=2048)return 74;
  }
  if(fgetc(file)!=EOF)return 75;
  fclose(file);
"""
    + host[b:]
)
host = host.replace(
    'int count=strchr("FSMRTPUYKQVNWAO",mode)?0:std::min(rows,850);', "int count=rows;"
)
assert "int count=rows;" in host
Path("driver.cu").write_text(host)
