"""Control width and occupancy independently for the dense-prefix workload."""
from contextlib import redirect_stdout
import io,runpy
with redirect_stdout(io.StringIO()) as out:
    runpy.run_path('tools/sweep.py')
src=out.getvalue()
src=src.replace('rows=144, width=', 'rows=atoi(getenv("ROWS")), width=')
src=src.replace('if(width<32768','if(rows<1 || rows>1024 || width<32768')
src=src.replace('||r>=850) {',') {').replace('std::min(rows,850);','rows;')
assert 'r>=850' not in src and 'std::min(rows,850)' not in src
print(src)
