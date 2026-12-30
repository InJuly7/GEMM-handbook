"""Audit and render W4A8 reconstruction, alternative order and reverse experiments."""
import hashlib
import json
import re
import sys
import gzip
from pathlib import Path
from statistics import median

from check import BASE, TAGS, CASES, DISPATCH, LIMIT, check_build, source_paths, digest, pair, read_run, require
from report import FIELDS, pct, value, throughput

ROOT = BASE / 'reports'
PAGES = ROOT / 'route'
REF = 'original'
END = 's20_lop'
START = 's00_mma'
UPSTREAM = 'https://github.com/vllm-project/humming/blob/2c3631b780f7ae76fccf8f615a392963a483c0dc/humming/include/humming/'
BOOK = Path('third-party/kernel-opt-handbook')
KEYS = ('HMMA.', 'QGMMA.', 'F2FP.F16.E4M3.UNPACK_B', 'F2FP.', 'PRMT', 'LOP3', 'IDP.4A', 'LDGSTS', 'SYNCS.', 'UTMALDG',
        'UTMASTG', 'UTMAPF', 'USETMAXREG', 'LDS.128', 'LDS.U8', 'SHFL', 'LDL.', 'STL.')
EXTRA = [('共享写冲突', 'l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum', 1)]
# Direct parent IDs are recorded in the source. The order here is also checked at report time.
KEEP = 's00 p01 p02 p03 p04 p05 p06 p07 p08 p09'.split()


def strategies():
    lessons = {it['id']: it['path'] for it in json.loads((BOOK / 'curriculum.json').read_text())['lessons']}
    data = {}
    for line in (BASE / 'tools/strategies.tsv').read_text().splitlines():
        if line.startswith('#'):
            continue
        ids, strategy, file, reason = line.split('\t')
        name, pos = file.split(':')
        file = name + '.cuh'
        src = Path('third-party/humming/humming/include/humming') / file
        require(0 < int(pos) <= len(src.read_text().splitlines()), file)
        require((BOOK / lessons[strategy]).is_file(), strategy)
        for key in ids.split():
            require(key not in data, key)
            data[key] = dict(strategy=strategy, example=lessons[strategy], reason=reason, site=file + '#L' + pos)
    return data


def inspect(out, row):
    src = row['src']
    n, d = src.stem, out / src.stem
    s = src.read_text()
    check_build(d, src)
    require(s.count('int main(') == 1 and any(path.as_posix() in s for path in source_paths(src)) and 'CUBLAS_COMPUTE_32F_PEDANTIC' in s, src)
    if n in (REF, END):
        spec = s.split('#include <humming/kernel/common.cuh>')[1].split('#include <humming/kernel/process.cuh>')[0]
        normalized = re.sub(r'\s', '', spec).replace('""', '')
        require(hashlib.sha256(normalized.encode()).hexdigest() == DISPATCH, 'JIT configuration differs')
    k = out / 'kda' / n
    rep = out / (n + '.ncu-rep')
    require((k / 'rep.sha').read_text().split()[0] == digest(rep), f'stale profile {n}')
    prof = (d / 'profile.log').read_text()
    require(prof.count('Profiling "humming"') == 1 and 'case=mixed' in prof and '==PROF== Report:' in prof, n)
    cover = json.loads((k / 'coverage.json').read_text())[n]
    require('humming<' in cover['kernel'] and cover['valid'] >= 118, n)
    m = {v['name']: v['value'] for v in json.loads((k / f'metrics_all_{n}.json').read_text())}
    launch = tuple(m['launch__' + key] for key in ('grid_size', 'block_size', 'shared_mem_per_block_dynamic'))
    flags = dict(re.findall(r'^#define HUMMING_(\w+) (\d+)$', s.split('// Inlined from humming/utils/storage.cuh')[0], re.M))
    require(launch[:2] == (int(re.search(r'Grid = (\d+);', s)[1]), int(flags['NUM_THREADS'])), launch)
    require(m['smsp__pcsamp_sample_count'] > 0, n)
    if n in (REF, END):
        require(launch == (78, 384, 161792), launch)
    hot = (k / f'stall_hotspots_{n}.txt').read_text().split('Waiting, by site')[1]
    site = re.search(r'^  all warps +(.+?) +(\d+) +(\d+\.\d+%) +(\S+) +0x[0-9a-f]+ +(\S+)', hot, re.M)
    require(site, n)
    sass, = [z for z in gzip.open(d / 'sass.gz', 'rt').read().split('Function : ') if z.startswith('_Z7humming')]
    inst = re.findall(r'/\* (0x\w+) \*/', sass)
    ops = {op: sass.count(op) for op in KEYS}
    wg = flags['MMA_TYPE_ID'] == '1'
    require(inst and bool(ops['QGMMA.']) == wg and bool(ops['HMMA.']) != wg, n)
    require(('UTMASTG' in sass) == (flags['USE_TMA_C'] == '1'), n)
    require(('USETMAXREG' in sass) == (flags['USE_WARP_SPEC'] == '1'), n)
    if wg:
        require('QGMMA.64x' + flags['BLOCK_SHAPE_M'] + 'x32.F32.E4M3.E4M3' in sass, n)
    if n in (REF, END):
        require(ops['QGMMA.'] == 32 and ops['UTMAPF'] == 3 and ops['IDP.4A'] and ops['UTMALDG'], n)
    row.update(sha=digest(src), ops=ops, metrics=m, wait=site.groups(), cov=cover, samples={}, error={}, launch=launch,
               code=hashlib.sha256(''.join(inst).encode()).hexdigest(), wg=wg, flags=flags)
    for c in CASES:
        runs = [read_run(d / f'{t}-{c}.log', c, launch) for t in TAGS]
        row['samples'][c] = dict(zip(TAGS, [v[0] for v in runs]))
        row['error'][c] = tuple(map(max, zip(*(v[1] for v in runs))))
        row[c] = median(runs[0][0] + runs[1][0])



def audit_edge(n, parent, row):
    # Match the actual JIT configuration before storage.cuh supplies defaults for other architectures.
    changes = {
        's05 s12 p01 a06': 'NUM_STAGES',
        's06 p02': 'MMA_TYPE_ID',
        's07': 'USE_TMA',
        's08 p13 a02': 'USE_TMA_A',
        's09 a03': 'USE_TMA_B',
        's10 p12 a04': 'USE_TMA_BS',
        's11 p14 a05': 'USE_TMA_C',
        's13 p07 q10': 'NUM_LOAD_THREADS NUM_THREADS USE_WARP_SPEC',
        's14 a07': 'CONSUMER_REGISTERS PRODUCER_REGISTERS',
        's15 p09 q07 a21': 'CONSUMER_STAGE_UNROLL',
        's16': 'BLOCK_SHAPE_M',
        's17 q08 q09 a22': 'WGMMA_SPLIT_ISSUE_WAIT',
        'p11': 'USE_TMA USE_TMA_B',
        'a23': 'PRODUCER_STAGE_UNROLL',
        'a32': 'RASTER_GROUP_M',
        'a33': 'BLOCK_SHAPE_K',
        'a34': 'BLOCK_SHAPE_N NUM_MATH_THREADS NUM_THREADS',
        'a37': 'SMEM_REUSE_MODE_ID',
    }
    allowed = {k: set(v.split()) for group, v in changes.items() for k in group.split()}
    old, new = parent['flags'], row['flags']
    changed = {k for k in old.keys() | new.keys() if old.get(k) != new.get(k)}
    require(changed == allowed.get(key(n), set()), f'{n} unexpected configuration delta {changed}')
    grid_changed = parent['launch'][0] != row['launch'][0]
    require(grid_changed == (key(n) in ('s04', 'p08', 'q11', 'a01')), n)
    if grid_changed:
        require(parent['code'] == row['code'], f'{n} should only change the launch')
    op = row['ops']
    prefetch = {'s13c': 0, 's13d': 1, 's13e': 2, 's13f': 3, 'a39': 2, 'a40': 2, 'a41': 2}
    if key(n) in prefetch:
        require(op['UTMAPF'] == prefetch[key(n)], n)
    if key(n) in ('a13', 'a14'):
        require(op['LDS.U8'] > 0, n)
    if key(n) == 'a42':
        require(op['LDS.128'] < parent['ops']['LDS.128'], n)
    if key(n) == 'a27':
        require(op['SHFL'] < parent['ops']['SHFL'], n)
    if key(n) in ('s00a', 'p03'):
        require(not parent['ops']['LDGSTS'] and op['LDGSTS'], n)
    if key(n) == 's18':
        require(not parent['ops']['IDP.4A'] and op['IDP.4A'], n)


def collect(out, groups=('steps', 'performance', 'ablations')):
    book = strategies()
    env = (out / 'env.txt').read_text()
    headers = re.findall(r'^([0-9a-f]{64})  (third-party/.*)$', env, re.M)
    require(len(headers) > 30 and all(digest(Path(p)) == h for h, p in headers), 'Humming header mismatch')
    require('H20-3e' in env and 'V12.8.93' in env, 'device/toolchain mismatch')
    rows = {}
    prev = '-'
    rows[REF] = dict(src=BASE / 'reference/original.cu', parent='-', title='原版参照', **book['s20'])
    inspect(out, rows[REF])
    for group in groups:
        for src in sorted((BASE / group).glob('*.cu')):
            n, parent, title = src.read_text().splitlines()[1][3:].split(' | ')
            require(n == src.stem and n not in rows, src)
            if group == 'steps':
                require(parent == prev, n)
                prev = n
            key = n.split('_')[0]
            row = dict(src=src, parent=parent, title=title, **book[key])
            inspect(out, row)
            if parent != '-':
                audit_edge(n, rows[parent], row)
                pair(out, src, row['strategy'], rows[parent], row)
            rows[n] = row
    require(prev == END and rows[END]['code'] == rows[REF]['code'], 'reference code differs')
    return rows


def key(n):
    return n.split('_')[0]


def verify_ws(out, rows):
    # Reverse only warp specialization on the unrolled, persistent successor.
    enabled, disabled = 'p09_unroll', 'q11_grid'
    site = out / 'confirm'
    repeat = {}
    for n in (enabled, disabled):
        r = rows[n]
        require((site / n / 'source.sha').read_text() == (out / n / 'source.sha').read_text(), n)
        samples = {c: {t: read_run(site / n / f'{t}-{c}.log', c, r['launch'])[0] for t in TAGS} for c in CASES}
        repeat[n] = dict(samples=samples, src=r['src'])
    a, b = rows[enabled], rows[disabled]
    require(a['launch'][0] == b['launch'][0] == 78 and a['flags']['CONSUMER_STAGE_UNROLL'] == '3', enabled)
    require({k for k in a['flags'] if a['flags'][k] != b['flags'][k]} ==
            {'NUM_THREADS', 'NUM_LOAD_THREADS', 'USE_WARP_SPEC'}, 'reverse comparison changes more than WS')
    pair(site, b['src'], 'warp-specialization', repeat[enabled], repeat[disabled])
    evidence = repeat[disabled]['cases']
    for c in CASES:
        require(all(-delta > max(LIMIT, evidence[c]['noise']) for delta in evidence[c]['gain']),
                f'warp specialization synergy missing for {c}')
    rows['p07_ws']['synergy'] = evidence


def synergy_table(evidence):
    lines = ['', '### 固定后继的反向复测', '',
             '保留常驻 78 CTA 与三级消费展开，单独关闭生产组。'
             '[p09_unroll](p09_unroll.md) → [q11_grid](q11_grid.md) 在新进程中正序、逆序各复测一次，另做 A/A。'
             '下表负数表示关闭后变慢。', '',
             '| 输入 | 正序开 → 关 μs | 逆序开 → 关 μs | 关闭后的节时 | A/A 噪声 |',
             '|---|---:|---:|---|---:|']
    for c, case in evidence.items():
        med = [f"{median(v['parent_us']):.2f} → {median(v['child_us']):.2f}" for v in case['rounds']]
        lines.append(f"| {c} | {' | '.join(med)} | {' / '.join(map(pct,case['gain']))} | {case['noise']:.4%} |")
    lines += ['', '四次退化均超过 0.5% 和各自 A/A 噪声。因此保留 p07，但不将其单步标为加速。'
              '原始样本在 `$OUT/confirm/q11_grid.json`。']
    return lines


def path(rows):
    ordered = {key(n): n for n in rows}
    require(len(ordered) == len(rows), 'duplicate step ID')
    keep = [ordered[k] for k in KEEP]
    for p, n in zip(keep, keep[1:]):
        r = rows[n]
        require(r['parent'] == p, f'rebuild {n} from {p}')
        if key(n) == 'p01':
            require(keep[2] == 'p02_wgmma' and r['flags']['NUM_STAGES'] == '3', n)
            require('static_assert(!kUseWgmma || TuningConfig::kNumStages >= 3);' in
                    Path('third-party/humming/humming/include/humming/utils/context.cuh').read_text(), n)
        elif key(n) == 'p07':
            require('synergy' in r and keep[-1] == 'p09_unroll', 'missing reverse WS experiment')
        else:
            require(r['stable'] and r['gain'] > LIMIT, f'retest/prune {n}')
    return keep


def disposition(n, r):
    if n == REF:
        return '上游参照'
    if n == START:
        return '共同起点'
    if key(n) == 'p01':
        return 'WGMMA 硬依赖'
    if 'synergy' in r:
        return '协同保留'
    if key(n) in KEEP:
        return '性能主线'
    if n == END:
        return '还原终点'
    if n.startswith('a'):
        return '反向实验'
    return '还原实验' if n.startswith('s') else '顺序实验'


def verdict(r):
    if 'gain' not in r:
        return '—'
    if r['gain'] < -LIMIT:
        return '回退'
    if r['gain'] <= LIMIT:
        return '±0.5% 内'
    return '稳定加速' if r['stable'] else '未稳定'


def link(n, folder=''):
    return f'[{n}]({folder}{n}.md)' if n != '-' else '—'


def table(title, names, rows):
    body = ['', '## ' + title, '', '| 版本与报告 | 直接父版 | 单项变化 | unit μs | mixed μs | TFLOP/s | mixed 正 / 逆 | 平均节时 | 收益 | 四轮过噪声 | 去向 |',
            '|---|---|---|---:|---:|---:|---|---:|---|---|---|']
    for n in names:
        r = rows[n]
        pair_text, avg, stable = '—', '—', '—'
        if 'gain' in r:
            pair_text = ' / '.join(map(pct, r['cases']['mixed']['gain']))
            avg = pct(r['gain'])
            stable = '是' if r['stable'] else '否'
        body.append(f"| {link(n,'route/')} | {link(r['parent'],'route/')} | [{r['title']}](../{r['src'].relative_to(BASE)}) | "
                    f"{r['unit']:.2f} | {r['mixed']:.2f} | {throughput(r):.2f} | {pair_text} | {avg} | {verdict(r)} | {stable} | {disposition(n,r)} |")
    return body


def metrics(rows, group):
    lines = ['| 指标 | ' + ' | '.join(map(link, group)) + ' |', '|---|' + '---:|' * len(group)]
    for label, code, scale in FIELDS + EXTRA:
        lines.append(f'| {label} | ' + ' | '.join(f'{value(rows[n],code,scale):.3f}' for n in group) + ' |')
    for op in KEYS:
        lines.append(f'| 静态 {op} | ' + ' | '.join(str(rows[n]['ops'][op]) for n in group) + ' |')
    return lines


def page(n, rows):
    r = rows[n]
    p = r['parent']
    k = key(n)
    g, t, b = r['launch']
    conv = 'WGMMA RS' if r['wg'] else 'warp MMA'
    gold = '上游 original' if r['wg'] else '同算术路径 s00_mma'
    first, second = r['error']['mixed']
    kind, count, share, location, instruction = r['wait']
    children = [v for v, row in rows.items() if row['parent'] == n]
    group = list(dict.fromkeys(([p] if p != '-' else []) + [n, REF]))
    body = [f"# {n} · {r['title']}", '',
            f"[路线总表](../route.md) · [独立源码](../../{r['src'].relative_to(BASE)}) · 直接父版 {link(p)} · [复现](../../README.md#复现整核实验)", '',
            f"**{disposition(n,r)}**　mixed {r['mixed']:.2f} μs，{throughput(r):.2f} TFLOP/s。unit {r['unit']:.2f} μs。", '',
            f"H20-3e，M4096 N8192 K8192，E4M3 × MXFP4 G32，FP32 累加、FP16 输出。{conv}，grid {g}，block {t}，动态共享 {b} B。", '',
            f"[上游 {r['site']}]({UPSTREAM}{r['site']}) · [{r['strategy']}](../../../../{BOOK}/{r['example']})", '',
            r['reason'] if n != REF else '上游 JIT 特化同时用于 WGMMA 版本逐位校验和同环境性能参照。']
    if 'gain' in r:
        body += ['', f"**mixed 平均节时 {pct(r['gain'])}，{verdict(r)}。** "
                 + ('unit、mixed 正逆四轮均超过各自 A/A 噪声。' if r['stable'] else '未通过两输入四轮的稳定加速检查。'),
                 '', '| 输入 | 正序父 → 子 μs | 逆序父 → 子 μs | 正 / 逆节时 | A/A 噪声 |', '|---|---|---|---|---:|']
        for c, data in r['cases'].items():
            med = [f"{median(v['parent_us']):.2f} → {median(v['child_us']):.2f}" for v in data['rounds']]
            body.append(f"| {c} | {' | '.join(med)} | {' / '.join(map(pct, data['gain']))} | {data['noise']:.4%} |")
        if r['code'] == rows[p]['code']:
            body += ['', '目标 SASS 与父版相同。' + ('仅 launch 网格不同。' if g != rows[p]['launch'][0] else '不能据此认定源码改写本身有独立收益。')]
        if k == 'p01':
            body += ['', '该步回退。仅因 [context.cuh:99](' + UPSTREAM + 'utils/context.cuh#L99) 的静态断言，'
                     '后继 [p02](p02_wgmma.md) 在这份 Humming 实现中不能从二级流水实例化。']
        if r['wg'] != rows[p]['wg']:
            body += ['', '此边改变实际运算路径。warp MMA 生成 FP16 解包与 HMMA，WGMMA 生成原生 E4M3 QGMMA，'
                     'mixed 舍入会改变。收益不能只归于异步发射。']
    if 'synergy' in r:
        body += synergy_table(r['synergy'])
    if k in ('a02', 'a03', 'a04'):
        only_prefetch = {'a02': 'a39_pa', 'a03': 'a40_pb', 'a04': 'a41_ps'}[k]
        body += ['', f'该张量回到 cp.async 后不再拥有对应的 TMA 预取。单关预取见 {link(only_prefetch)}。'
                 '仅改载入的正向对照见 s08、s09、s10。']
    if k == 'a12':
        body += ['', '编译器可以将连续的标量表达式重新合并。查看 [限制合并的 32 位读取](a42_volatile.md) 的 LDS.128 数量。']
    if n in (REF, END):
        body += ['', '两版 JIT 特化指纹及目标 SASS 编码相同，混合输入额外做逐位比对。']
    body += ['', '## 指标与验证', '', f"Tensor 活跃 {value(r,*FIELDS[0][1:]):.2f}%，动态 warp 指令 {value(r,*FIELDS[2][1:]):.2f} M。"
             f"KDA 等待样本最多的位置为 `{location}` 的 `{instruction}`，{kind} 共 {count} 个，占全部样本的 {share}。"
             '采样位置只用于定位，节时由 CUDA Event 判断。']
    if children:
        body += ['', '| 后继 | 要验证的机制 | Tensor % | 动态指令 M | mixed 节时 | 结论 |', '|---|---|---:|---:|---:|---|']
        for child in children:
            v = rows[child]
            body.append(f"| {link(child)} | {v['reason']} | {value(v,*FIELDS[0][1:]):.2f} | {value(v,*FIELDS[2][1:]):.2f} | "
                        f"{pct(v['gain'])} | {verdict(v)} |")
    body += ['', '### NCU 与目标 SASS', ''] + metrics(rows, group)
    body += ['', f'每次计时前后检查 33,554,432 个元素。unit 对 FP32 误差为零，mixed 最大绝对误差 {first:.7f}，相对 L2 {second:.9f}。'
             f'批测另与{gold}逐位一致。', '', '<details><summary>七批 CUDA Event 样本，单位 μs</summary>', '',
             '| 输入 | 顺序 | 每批三次的单次均值 |', '|---|---|---|']
    for case in CASES:
        for tag in TAGS:
            body.append(f"| {case} | {tag} | " + ', '.join(f'{x:.6f}' for x in r['samples'][case][tag]) + ' |')
    cov = r['cov']
    body += ['', '</details>', '', f"KDA {cov['valid']}/{cov['total']}，原始指标 {cov['raw_count']}。"
             f"本地证据 `$OUT/{n}.ncu-rep`、`$OUT/kda/{n}/`、`$OUT/{n}/`。", '',
             f"源码 SHA-256　`{r['sha']}`", '', f"目标指令编码 SHA-256　`{r['code']}`"]
    (PAGES / (n + '.md')).write_text('\n'.join(body) + '\n')


def render(rows):
    PAGES.mkdir(exist_ok=True)
    require(set(strategies()) == {key(n) for n in rows if n != REF}, "incomplete source / strategy coverage")
    keep = path(rows)
    steps = [n for n in rows if n.startswith('s')]
    reverse = [n for n in rows if n.startswith('a')]
    tests = [n for n in rows if n.startswith(('p', 'q')) and n not in keep]
    best = min(rows, key=lambda n: rows[n]['mixed'])
    idx = ['# W4A8 整核拆分与实测', '',
           '[按原版还原](#按原版策略逐项还原) · [性能主线](#重新派生的性能主线) · [顺序实验](#优化顺序与未入选后继) · [反向实验](#反向实验)', '',
           '[方法与复现](../README.md) · [上游策略核对](../coverage.md) · [解码专项](index.md)', '',
           f"**还原 {len(steps)} 版，{rows[START]['mixed']/1000:.4f} → {rows[END]['mixed']/1000:.4f} ms，"
           f"{rows[START]['mixed']/rows[END]['mixed']:.2f}×。** 上游 {rows[REF]['mixed']/1000:.4f} ms。"
           f"筛选后的性能主线共 {len(keep)} 版，终点 {link(keep[-1],'route/')} 为 {rows[keep[-1]]['mixed']/1000:.4f} ms。"
           f"整核实验 mixed 中位数最低的是 {link(best,'route/')}，{rows[best]['mixed']/1000:.4f} ms。", '',
           'H20-3e，4096 × 8192 × 8192。每行点击版本看报告、点击变化看源码。正数表示节时，负数表示回退。'
           '每轮按直接父版算 1 − 子版中位数 / 父版中位数，正逆两个带符号结果取算术平均。独立耗时取 14 个批均值的中位数。', '',
           '性能主线单独重排、编译和测试，直接入选要超过 +0.5% 且在 unit 和 mixed 各两轮均超过 A/A 噪声。'
           '三级流水是 WGMMA 硬依赖，生产组的例外见 [p07 反向复测](route/p07_ws.md#固定后继的反向复测)。原版还原保留全部版本，反向实验的收益方向是关闭或替换该机制后相对父版的节时。']
    idx += table('按原版策略逐项还原', steps + [REF], rows)
    idx += table('重新派生的性能主线', keep, rows)
    idx += table('优化顺序与未入选后继', tests, rows)
    idx += table('反向实验', reverse, rows)
    idx += ['', '## 指标定义', '', 'PC 占比以 PC 总样本为分母。静态指令数仅统计目标函数，包含所有基本块。']
    idx += [f'- {name}　`{code}`' for name, code, _ in FIELDS + EXTRA]
    for n in rows:
        page(n, rows)
    (ROOT / 'route.md').write_text('\n'.join(idx) + '\n')
    print(f'{len(rows)} verified, performance chain {keep}, fastest {best}')


if __name__ == '__main__':
    directory = Path(sys.argv[1])
    results = collect(directory)
    verify_ws(directory, results)
    render(results)
