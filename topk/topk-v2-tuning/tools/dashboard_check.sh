#!/bin/bash
# Offline validation with Chrome. The test copy lives outside the source tree.
set -eo pipefail
cd "$(dirname "$0")"/..
d=$(mktemp -d /tmp/topk-dash-XXXXXX)
python3 -B - "$d" <<'PY'
from pathlib import Path
import sys
test="""
let tests=0,groups=0,cases=0;
if(!get('pmcInfo').textContent.includes('104.40 μs') || !get('pmcInfo').textContent.includes('bs3 107.28 μs'))throw Error('default counter comparison');
if(get('batch').value!=='general'||get('grid').rows.length!==24)throw Error('default grid');
for(const [i,btn] of [...get('presets').children].entries()){
  btn.click();
  if(i===1&&!get('pmc').textContent.includes('-75.19%'))throw Error('scatter writes');
  const [,g,m,a,b,t]=presets[i];
  if(btn.getAttribute('aria-pressed')!=='true'||!get('pmcInfo').textContent.includes(b+' ')||
     !get('times').textContent.includes(b)||!get('paths').textContent.includes(b))throw Error(g+m+a+b+t);
}
if(!get("pmc").textContent.includes("每线程私有段 B"))throw Error("missing scratch metadata");
for(const g of Object.keys(PMC)){
  get('pmcRun').value=g;
  for(const stage of ['ragged','repair']){
    get('pmcStage').value=stage;pmcVersions();
    for(const key of Object.keys(PMC[g][stage])){
      get('pmcB').value=key;renderPMC();
      if(get('pmc').rows.length<8||/undefined|NaN|Infinity/.test(get('pmc').textContent))throw Error(g+key);
      tests++;
    }
  }
}
for(const g of Object.keys(T)){
  get('batch').value=g;batch();
  if(get('grid').rows.length!==1+Object.keys(T[g]).length)throw Error(g);
  groups++;
  for(const key of Object.keys(T[g])){
    get('case').value=key;newcase();
    if(get('times').rows.length!==T[g][key].length||/undefined|NaN|Infinity/.test(get('times').textContent))throw Error(g+key);
    cases++;
  }
}
for(const mode of Object.keys(P)){
  get('mode').value=mode;display();
  if(!get('paths').rows.length)throw Error(mode);
}
document.body.textContent='verified '+tests+' PMC rows, '+groups+' timing batches, '+cases+' cases, '+Object.keys(P).length+' trace groups';
"""
source=Path('dashboard.html').read_text()
assert source.count('</script>')==1
(Path(sys.argv[1])/'test.html').write_text(source.replace('</script>',test+'</script>'))
PY
google-chrome --no-first-run --disable-gpu --disable-background-networking --headless --user-data-dir="$d/profile" --dump-dom "file://$d/test.html" >"$d/dom" 2>"$d/log"
grep -oE '<body>verified [^<]+' "$d/dom" |sed 's/<body>//'
