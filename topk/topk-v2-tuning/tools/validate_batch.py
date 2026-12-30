"""Run the existing independent oracle suites in one Python process per device batch."""
from contextlib import redirect_stdout
import gc
from pathlib import Path
import runpy
import sys

sys.path.insert(0, str(Path('acceptance').resolve()))
import check_outputs as audit

def run(batch,libs):
    assert libs and all(Path(lib).is_file() for lib in libs)
    original=audit.rows
    for script,tag in [
        ('acceptance/check_outputs.py',batch+'-standard'),
        ('tools/check_runs.py',batch+'-runs'),
        ('tools/frontier_extended.py','extended-frontier-'+batch),
        ('tools/compact_cases.py','compact-'+batch),
        ('tools/window_cases.py','window-'+batch),
        ('tools/plateaus.py','plateaus-'+batch),
        ('tools/repeat.py','repeat-'+batch),
    ]:
        audit.rows=original
        sys.argv=[script,*libs]
        log=Path('verify')/(tag+'.log')
        print(log,flush=True)
        with log.open('w') as f,redirect_stdout(f):
            runpy.run_path(script,run_name='__main__')
        gc.collect()

if __name__=='__main__':
    run(sys.argv[1],sys.argv[2:])
