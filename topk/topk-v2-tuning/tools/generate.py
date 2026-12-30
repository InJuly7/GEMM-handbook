"""Recreate standalone gfx938 candidates from q09. Run from topk-v2-tuning."""
from pathlib import Path

q = Path('../topk-v2/trial/q09.cu').read_text()
def save(name, label, src):
    lines = src.splitlines()
    lines[0] = f'// hipcc -O3 -std=c++20 --offload-arch=gfx938 {name}.cu -o test && ./test C'
    lines[2] = f'// {name} | {label}'
    Path('src', name+'.cu').write_text('\n'.join(lines)+'\n')

def unroll(src, n):
    return src.replace('#pragma unroll 1\n    for (uint32_t i = tx; i < span;', f'#pragma unroll {n}\n    for (uint32_t i = tx; i < span;')

def dual(src, words=2, factor=4):
    a = src.index('  // One bit per tie')
    b = src.index('\n}\n#endif', a)
    x = src[:a]+'''  // Store both masks in input order. Every wave writes a full pair of words,
  // including zeroes for invalid lanes. No atomicOr or strict-index allocation.
  constexpr uint32_t words = WORDS;
  constexpr uint32_t span = threads * words * 32;
  uint32_t base = 0;
  for (uint32_t start = 0; start < length && base < k; start += span) {
    const auto size = min(span, length - start);
#pragma unroll FACTOR
    for (uint32_t i = tx; i < span; i += threads) {
      const auto key = i < size ? extract_exact_bin<true>(in[start + i]) : 0u;
      const uint64_t eq = __ballot(i < size && key == threshold);
      const uint64_t gt = __ballot(key > threshold);
      if (tx % warpSize == 0) {
        const auto w = i / 32;
        smem.bits[w] = uint32_t(eq);
        smem.bits[w+1] = eq >> 32;
        smem.greater[w] = uint32_t(gt);
        smem.greater[w+1] = gt >> 32;
      }
    }
    __syncthreads();
    uint32_t tied[words], result[words], count = 0;
#pragma unroll
    for (uint32_t w = 0; w < words; ++w) {
      tied[w] = smem.bits[tx*words+w];
      result[w] = smem.greater[tx*words+w];
      count += __popc(tied[w]);
    }
    const auto ties = block_rank(count, smem.sums);
    uint32_t before = ties.before;
    count = 0;
#pragma unroll
    for (uint32_t w = 0; w < words; ++w) {
      auto word = tied[w];
      const auto n = __popc(word);
      if (before >= ties_left) word = 0;
      else if (before + n > ties_left) {
        auto rest = word;
        for (uint32_t j = before; j < ties_left; ++j) rest &= rest - 1;
        word ^= rest;
      }
      result[w] |= word;
      count += __popc(result[w]);
      before += n;
    }
    ties_left -= min(ties_left, ties.total);
    const auto rank = block_rank(count, smem.sums);
    write_bitmap<words>(result, out, offset, start, base + rank.before);
    base += rank.total;
  }'''.replace('WORDS',str(words)).replace('FACTOR',str(factor))+src[b:]
    return x.replace('bits[4 * TopKConfig::kBlockSize];\n  uint32_t greater[TopKConfig::kMaxTopK];', f'bits[{words} * TopKConfig::kBlockSize];\n  uint32_t greater[{words} * TopKConfig::kBlockSize];').replace('  uint32_t num_greater;\n','')

def popular(src):
    a = src.index('    for (uint32_t i = head + 4 * tx;', src.index('void repair_exact'))
    b = src.index('    __syncthreads();',a)
    return src[:a]+'''    const auto hot = (extract_exact_bin<true>(in[length / 2]) - threshold) >> shift;
    uint32_t local = 0;
    for (uint32_t i = head + 4 * tx; i < tail; i += 4 * threads) {
      AlignedVector<float, 4> v;
      v.load(in + i);
#pragma unroll
      for (uint32_t j = 0; j < 4; ++j) {
        const auto delta = extract_exact_bin<true>(v[j]) - threshold;
        const auto digit = delta >> shift;
        local += (delta <= limit && digit == hot);
        if (delta <= limit && digit != hot) atomicAdd(&smem.hist[shard][digit], 1u);
      }
    }
    if (local) atomicAdd(&smem.hist[shard][hot], local);
'''+src[b:]

save('u4','q09 unroll final scan 4',unroll(q,4))
save('u8','q09 unroll final scan 8',unroll(q,8))
save('d1','q09 dual ballot',dual(q,2,1))
save('d4','d1 unroll 4',dual(q))
save('d8','d1 unroll 8',dual(q,2,8))
save('h1','q09 local popular digit',popular(q))
save('hd','d4 local popular digit',popular(dual(q)))

def collapse(src, cache=False, un=1):
    a = src.index('    for (uint32_t i = head + 4 * tx;',src.index('void repair_exact'))
    b = src.index('#pragma unroll',a)
    c = src.index('    __syncthreads();',b)
    pre = '''    uint32_t hits = 0;
#pragma unroll UN
'''.replace('UN',str(un))
    x = src[:a]+pre+src[a:b]+'''      const bool same = (__float_as_uint(v[0]) == hot) & (__float_as_uint(v[1]) == hot) &
                        (__float_as_uint(v[2]) == hot) & (__float_as_uint(v[3]) == hot);
      if (__all(same)) {
        hits += 4 * __popcll(__ballot(1));
        continue;
      }
'''+src[b:c]+'''    const auto delta = extract_exact_bin<true>(__uint_as_float(hot)) - threshold;
    if (tx % warpSize == 0 && hits && delta <= limit)
      atomicAdd(&smem.hist[0][delta >> shift], hits);
'''+src[c:]
    x = x.replace('  // A normal bucket', '''  const auto hot = __float_as_uint(in[length/2]);
  // A normal bucket''')
    if cache:
        x = x.replace('  // A normal bucket', '''  // Remember uniform waves from the first pass for up to 32 vector groups.
  uint32_t uniform = 0;
  const int first_shift = narrow ? 9 : 27;
  // A normal bucket''').replace('      AlignedVector<float, 4> v;\n      v.load(in + i);\n      const bool same', '''      const uint32_t group = (i-head) / (4 * threads);
      const uint32_t bit = 1u << (group & 31u);
      if (group < 32 && (uniform & bit)) {
        hits += 4 * __popcll(__ballot(1));
        continue;
      }
      AlignedVector<float, 4> v;
      v.load(in + i);
      const bool same''').replace('      if (__all(same)) {','''      if (__all(same)) {
        if (shift == first_shift && group < 32) uniform |= bit;''')
    return x

save('w1','q09 merge uniform waves',collapse(q))
save('w2','w1 unroll 2',collapse(q,False,2))
save('w4','w1 unroll 4',collapse(q,False,4))
save('wc','w1 reuse uniform wave bits',collapse(q,True))
save('wc2','wc unroll 2',collapse(q,True,2))
save('wd','wc dual ballot',collapse(dual(q),True))
save('wd2','wd unroll 2',collapse(dual(q),True,2))

s = Path('../topk-v2-select/src/s02.cu').read_text()

def shorten(x):
    return x.replace('i = tx; i < span; i += threads) {\n      const auto key = i < size ? extract_exact_bin<true>(in[start + i]) : 0u;\n      if (i < size && key == threshold)', 'i = tx; i < size; i += threads) {\n      const auto key = extract_exact_bin<true>(in[start + i]);\n      if (key == threshold)')

def compress(x, direct=False):
    a = x.index('    const auto hot =',x.index('struct TopKStreaming'))
    b = x.index('      const auto bin =',a)
    c = x.index('    __syncthreads();',b)
    d = x.index('    // Phase 3:',c)
    x = x[:a]+'''    // Find an exact constant run around the sample. The first K equal
    // scores dominate all later copies, even at a cutoff tie.
    const auto mid = left_skip + (problem.seq_len - left_skip) / 2;
    const auto sample = problem.in[mid];
    const auto hot = extract_coarse_bin<kHistBits, true>(sample);
    uint32_t lo = left_skip, hi = problem.seq_len;
    uint32_t hits = 0;
    for_each_input(problem.in, problem.seq_len, [&](float val, uint32_t idx) {
      if (idx < left_skip) return;
      if (__float_as_uint(val) != __float_as_uint(sample)) {
        if (idx < mid) lo = max(lo, idx + 1);
        else hi = min(hi, idx);
      }
'''+x[b:c]+'''    __syncthreads();
    if (find_threshold<kExactLowIdx>(problem.topk, problem.seq_len - left_skip, smem, problem.out)) {
      // The coarse histogram is dead. Publish bounds via unused result slots.
      auto* bounds = smem->histogram;
      if (tx == 0) { bounds[0] = left_skip; bounds[1] = problem.seq_len; }
      __syncthreads();
#pragma unroll
      for (int m = 32; m; m >>= 1) {
        lo = max(lo, __shfl_xor(lo, m, 64));
        hi = min(hi, __shfl_xor(hi, m, 64));
      }
      if (tx % 64 == 0) {
        atomicMax(bounds, lo);
        atomicMin(bounds + 1, hi);
      }
      __syncthreads();
      if (tx == 0) {
        const uint32_t first = (bounds[0] + problem.topk + 3u) & ~3u;
        const uint32_t last = bounds[1] & ~3u;
        problem.out[2] = first - left_skip;
        problem.out[3] = last > first ? last - first : 0;
      }
      return;
    }

'''+x[d:]
    if direct:
        x = x.replace('        if (idx < mid) lo', '        if (idx < mid) lo').replace('''      }
      const auto bin = extract_coarse_bin<kHistBits, kExactLowIdx>(val);
      if (bin == hot) ++hits;
      else atomicAdd(&smem->histogram[bin], 1);''','''        const auto bin = extract_coarse_bin<kHistBits, kExactLowIdx>(val);
        if (bin == hot) ++hits;
        else atomicAdd(&smem->histogram[bin], 1);
      } else ++hits;''')
    x=x.replace('        out[1] = selected[1];','''        out[1] = selected[1];
        const bool packed = problem.seq_len > Register4::kMaxSeqLen && selected[1] != 0;
        out[2] = packed ? selected[2] : 0;
        out[3] = packed ? selected[3] : 0;''')
    x=x.replace('  const uint32_t hint = out[1];','''  const uint32_t hint = out[1];
  const uint32_t split = out[2], skip = out[3];
  length -= skip;
  const auto physical = [=](uint32_t i) { return i < split ? i : i + skip; };
  // Finish reading metadata before any wave writes the output.
  __syncthreads();''')
    a=x.index('SGL_DEVICE void repair_exact')
    b=x.index('\n}\n#endif',a)
    x=x[:a]+x[a:b].replace('in[tx]', 'in[physical(tx)]').replace('in[tail + tx]', 'in[physical(tail + tx)]').replace('v.load(in + i)', 'v.load(in + physical(i))').replace('in[start + i]', 'in[physical(start + i)]').replace('base + rank.before);','base + rank.before, split, skip);')+x[b:]
    return x.replace('uint32_t start, uint32_t pos) {','uint32_t start, uint32_t pos, uint32_t split = 0, uint32_t skip = 0) {').replace('      out[pos++] = offset + static_cast<int32_t>(start + 32 * (tx * Words + w) + __ffs(word) - 1);','''      const uint32_t index = start + 32 * (tx * Words + w) + __ffs(word) - 1;
      out[pos++] = offset + static_cast<int32_t>(index < split ? index : index + skip);''')

save('g0','s02 bounded bitmap loop',shorten(s))
save('g1','g0 compact exact plateau',compress(shorten(s)))
save('g2','g1 skip hot conversion',compress(shorten(s),True))
save('g3','s02 compact exact plateau + dual masks',compress(dual(s),True))

def gate(x, exact=False):
    a=x.index('    for_each_input(',x.index('    const auto sample =',x.index('struct TopKStreaming')))
    b=x.index('    __syncthreads();',a)
    pred = '__float_as_uint(sample) == __float_as_uint(problem.in[mid+1])' if exact else 'hot == extract_coarse_bin<kHistBits, true>(problem.in[mid+1])'
    x=x[:a]+'    const bool track = '+pred+''';
    if (track) {
'''+''.join('  '+line for line in x[a:b].splitlines(True))+'''    } else {
      for_each_input(problem.in, problem.seq_len, [&](float val, uint32_t idx) {
        if (idx >= left_skip)
          atomicAdd(&smem->histogram[extract_coarse_bin<kHistBits, true>(val)], 1);
      });
    }
'''+x[b:]
    return x.replace('      // The coarse histogram is dead.', '''      if (!track) {
        if (tx == 0) problem.out[2] = problem.out[3] = 0;
        return;
      }
      // The coarse histogram is dead.''')

def trim(x, words):
    a=x.index('  // One bit per tie')
    b=x.index('\n}\n#endif',a)
    return x[:a]+x[a:b].replace('threads * 128',f'threads * {words*32}').replace('w<4*threads',f'w<{words}*threads').replace('words[4]',f'words[{words}]').replace('w < 4;',f'w < {words};').replace('tx * 4 + w',f'tx * {words} + w').replace('write_bitmap<4>',f'write_bitmap<{words}>')+x[b:]

def sparse_dual(x):
    return x.replace('#pragma unroll 4\n    for (uint32_t i = tx; i < span;', '''    for (uint32_t w = tx; w < words*threads; w += threads)
      smem.bits[w] = smem.greater[w] = 0;
    __syncthreads();
#pragma unroll 1
    for (uint32_t i = tx; i < size;''')

g=gate(compress(shorten(s),True))
save('a0','g2 bypass if adjacent coarse bins differ',g)
save('a1','g2 bypass if adjacent values differ',gate(compress(shorten(s),True),True))
save('a2','a0 shrink tile to 32K',trim(g,1))
save('a3','a0 shrink tile to 64K',trim(g,2))
save('a4','a0 dual mask 32K',gate(compress(dual(s,1),True)))
save('a5','a4 scan only valid samples',sparse_dual(gate(compress(dual(s,1),True))))
save('a6','a5 with 64K tile',sparse_dual(gate(compress(dual(s,2),True))))

def boundary(x):
    ref=Path('../topk-v2-select/src/s11.cu').read_text()
    def pos(txt):
        a=txt.index('    // Phase 3:',txt.index('struct TopKStreaming'))
        return a,txt.index('    finish_candidates<',a)
    a,b=pos(x)
    i,j=pos(ref)
    return x[:a]+ref[i:j]+x[b:]

def extra(x):
    return x.replace("    } else if(mode=='U') {", """    } else if(mode=='D' || mode=='J'){
      // D has no exact constant run. J interleaves spikes through the row.
      for(int i=0;i<n;i++) {
        const unsigned u=uint32_t(i)*2654435761u+uint32_t(r)*37u;
        if(mode=='D'||i%16==0) x[i]=-1.f+float(u%3073)*0x1p-24f;
      }
      x[n-1]=INFINITY;
      std::vector<int> v(n);
      std::iota(v.begin(),v.end(),0);
      std::partial_sort(v.begin(),v.begin()+k,v.end(),[&](int a,int b){
        return x[a]>x[b] || (x[a]==x[b] && a<b);
      });
      std::sort(v.begin(),v.begin()+k);
      std::copy_n(v.begin(),k,dst);
    } else if(mode=='U') {""").replace('if(run(i,4)) count=rows;', 'if(run(i,4)||mode==\'D\'||mode==\'J\') count=rows;')

def masks(src, gated=True):
    x=compress(dual(src,1),True)
    return sparse_dual(gate(x) if gated else x)

def vectors(x, factor=1):
    a=x.index('      for_each_input(',x.index('    if (track) {'))
    b=x.index('      if (hits)',a)
    return x[:a]+'''      const auto consume = [&](float val, uint32_t idx) {
        if (idx < left_skip) return;
        const auto bin = extract_coarse_bin<kHistBits, true>(val);
        if (bin == hot) ++hits;
        else atomicAdd(&smem->histogram[bin], 1);
      };
      // Skip conversion for an entire equal float4. Exclude mixed vectors
      // conservatively from the removable run, including any partial tail.
      const auto tail = problem.seq_len & ~3u;
      hi = tail;
#pragma unroll FACTOR
      for (uint32_t idx = 4*tx; idx < tail; idx += 4*kBlockSize) {
        vec_t v;
        v.load(problem.in + idx);
        const auto h = __float_as_uint(sample);
        if ((__float_as_uint(v[0]) == h) & (__float_as_uint(v[1]) == h) &
            (__float_as_uint(v[2]) == h) & (__float_as_uint(v[3]) == h) & (idx >= left_skip)) {
          hits += 4;
        } else {
          if (idx < mid) lo = max(lo, idx + 4);
          else hi = min(hi, idx);
#pragma unroll
          for (uint32_t j=0; j<4; ++j) consume(v[j], idx+j);
        }
      }
      if (tx < problem.seq_len-tail) consume(problem.in[tail+tx], tail+tx);
'''.replace('FACTOR',str(factor))+x[b:]

b=extra(boundary(masks(s)))
save('b0','a5 s11 normal boundary',b)
save('b1','b0 float4 run bounds',vectors(b))
save('b2','b1 unroll 2',vectors(b,2))
save('b3','b1 unroll 4',vectors(b,4))
save('b4','b0 no sampling gate',extra(boundary(masks(s,False))))
save('b5','b0 skip run detection if only coarse equality',b.replace('    if (track) {','''    const bool equal = __float_as_uint(sample) == __float_as_uint(problem.in[mid+1]);
    if (track && !equal) {
      for_each_input(problem.in, problem.seq_len, [&](float val, uint32_t idx) {
        if (idx < left_skip) return;
        const auto bin = extract_coarse_bin<kHistBits, true>(val);
        if (bin == hot) ++hits;
        else atomicAdd(&smem->histogram[bin], 1);
      });
      if (hits) atomicAdd(&smem->histogram[hot], hits);
    } else if (track) {''').replace('      if (!track) {','      if (!track || !equal) {'))

def ordered(x):
    # Only keys inside a single normal bin matter during the radix rounds.
    return x.replace('  // A normal bucket spans', '''  // Opposite-sign values map to the other half of uint32. Same-sign
  // NaNs stay beyond infinity. Neither can fall inside a normal bucket.
  const uint32_t mask = bin < 0x800 ? 0xffffffffu : 0x80000000u;
  const auto radix_key = [=](float v) {
    return narrow ? (__float_as_uint(v) ^ mask) : extract_exact_bin<true>(v);
  };
  // A normal bucket spans''').replace('extract_exact_bin<true>(v[j]) - threshold','radix_key(v[j]) - threshold').replace('extract_exact_bin<true>(value) - threshold','radix_key(value) - threshold')

def fp_compare(x):
    return x.replace('  // Store both masks','''  // Only normal finite thresholds use FP32 comparison (NaNs compare false).
  const float cutoff = __uint_as_float(threshold ^ (bin < 0x800 ? 0xffffffffu : 0x80000000u));
  // Store both masks''').replace('''      const auto key = i < size ? extract_exact_bin<true>(in[physical(start + i)]) : 0u;
      const uint64_t eq = __ballot(i < size && key == threshold);
      const uint64_t gt = __ballot(key > threshold);''','''      const auto val = in[physical(start + i)];
      const auto key = extract_exact_bin<true>(val);
      const uint64_t eq = __ballot(narrow ? val == cutoff : key == threshold);
      const uint64_t gt = __ballot(narrow ? val > cutoff : key > threshold);''')

def specialize(x):
    a=x.index('SGL_DEVICE void repair_exact(')
    b=x.index('  const bool narrow =',a)
    c=x.index('  uint32_t threshold',b)
    d=x.index('\n}\n#endif',c)
    return x[:a]+'template<bool narrow>\n'+x[a:b].replace('repair_exact(', 'repair_impl(')+x[c:d]+'''
}

SGL_DEVICE void repair_exact(const float* in, int32_t* out, uint32_t length, int32_t offset, RepairSmem& smem) {
  const uint32_t bin = uint32_t(out[1]) >> 12;
'''+x[b:c]+'''  if (narrow) repair_impl<true>(in, out, length, offset, smem);
  else repair_impl<false>(in, out, length, offset, smem);'''+x[d:]

def dense(x):
    return x.replace('''    for (uint32_t w = tx; w < words*threads; w += threads)
      smem.bits[w] = smem.greater[w] = 0;
    __syncthreads();''','''    // Fully covered words are assigned by the ballots below.
    for (uint32_t w = tx + 2 * ((size+63)/64); w < words*threads; w += threads)
      smem.bits[w] = smem.greater[w] = 0;''')

b5=Path('src/b5.cu').read_text()
c0=specialize(b5)
c1=ordered(c0)
c2=fp_compare(c1)
c3=dense(c2)
save('c0','b5 specialize full vs normal',c0)
save('c1','c0 radix uses sign-specific XOR',c1)
save('c2','c1 compare normal cutoff in FP32',c2)
save('c3','c2 zero only missing wave masks',c3)
save('c4','b5 zero only missing wave masks',dense(b5))
save('c5','c3 unroll 4 final loop',c3.replace('#pragma unroll 1\n    for (uint32_t i = tx; i < size;', '#pragma unroll 4\n    for (uint32_t i = tx; i < size;'))
save('c6','c3 64K masks',c3.replace('bits[1 * TopKConfig','bits[2 * TopKConfig').replace('greater[1 * TopKConfig','greater[2 * TopKConfig').replace('constexpr uint32_t words = 1;', 'constexpr uint32_t words = 2;'))

# All counts in a <=32768-item tile fit in 16 bits, including the inclusive
# sum. This packs two independent rank scans into each 32-bit addition.
def paired(x):
    assert 'constexpr uint32_t words = 1;' in x
    a=x.index('      count += __popc(tied[w]);')
    b=x.index('    write_bitmap<words>',a)
    return x[:a]+'''      count += __popc(tied[w]) + (__popc(result[w]) << 16);
    }
    static_assert(span < 65536);
    const auto both = block_rank(count, smem.sums);
    uint32_t before = both.before & 65535u;
    const auto used = min(ties_left, both.total & 65535u);
    const BlockRank rank{(both.before >> 16) + min(before, ties_left), (both.total >> 16) + used};
    auto word = tied[0];
    if (before >= ties_left) word = 0;
    else if (before + __popc(word) > ties_left) {
      auto rest = word;
      for (uint32_t j = before; j < ties_left; ++j) rest &= rest - 1;
      word ^= rest;
    }
    result[0] |= word;
    ties_left -= used;
'''+x[b:]

def halfblock(x):
    a=x.index('struct RepairSmem')
    b=x.index('SGL_DEVICE void repair_exact',a)
    return (x[:a]+x[a:b].replace('TopKConfig::kBlockSize','512u')+x[b:]).replace(
        '  const auto prefix = warp_inclusive_sum(lane, sums[lane]);',
        '  const auto prefix = warp_inclusive_sum(lane, lane < blockDim.x / kWarpSize ? sums[lane] : 0u);'
    ).replace('topk_repair_kernel<<<blocks,1024>>>','topk_repair_kernel<<<blocks,512>>>').replace(
        '&active,f,1024,0','&active,f,f==(const void*)topk_repair_kernel?512:1024,0').replace(
        'TOPK_KERNEL void topk_repair_kernel','__global__ __launch_bounds__(512, 2) void topk_repair_kernel')

def shard(x,n):
    return x.replace('uint32_t kShards = 1;',f'uint32_t kShards = {n};').replace('const auto shard = tx % shards;', 'const auto shard = (tx / 64) % shards;')

def nodigit(x):
    a=x.index('        // Merge the lane-zero digit')
    b=x.index('\n      }\n    }\n    __syncthreads();',a)
    return x[:a]+'''        if (delta <= limit) atomicAdd(&smem.hist[shard][digit], 1u);'''+x[b:]

def current(name,label,x):
    save(name,label,x.replace('gfx938 s02.cu',f'gfx938 {name}.cu'))
p0=paired(c3)
current('p0','c3 packed dual rank',p0)
current('p1','p0 repair 512 threads',halfblock(p0))
current('p2','p0 four wave shards',shard(p0,4))
current('p3','p0 eight wave shards',shard(p0,8))
current('p4','p0 simple atomics',nodigit(p0))
current('p5','p2 simple atomics',nodigit(shard(p0,4)))
current('p6','p1 four wave shards',shard(halfblock(p0),4))

def cache(x,n):
    x=x.replace('template<bool narrow>\nSGL_DEVICE void repair_impl','template<bool narrow, int items = 0>\nSGL_DEVICE void repair_impl')
    a=x.index('  // A normal bucket spans')
    b=x.index('    const auto add =',a)
    c=x.index('    __syncthreads();',b)
    d=x.index('#pragma unroll 1\n    for (uint32_t i = tx; i < size;',c)
    e=x.index('    __syncthreads();',d)
    f=x.index('  if (narrow) repair_impl',e)
    return x[:a]+'''  // Small logical windows can stay in registers across all three reads.
  float resident[items ? items : 1];
  if constexpr (items > 0) {
#pragma unroll
    for (uint32_t j=0; j<items; ++j) {
      const uint32_t i = tx + j*threads;
      resident[j] = i < length ? in[physical(i)] : 0.f;
    }
  }
'''+x[a:b]+'''    if constexpr (items > 0) {
#pragma unroll
      for (uint32_t j=0; j<items; ++j) {
        const auto delta = radix_key(resident[j]) - threshold;
        const auto digit = delta >> shift;
        const bool valid = tx + j*threads < length && delta <= limit;
        const auto first = __shfl(valid ? digit : bins, 0);
        const auto votes = __ballot(valid && digit == first);
        if (valid && (digit != first || tx % warpSize == 0))
          atomicAdd(&smem.hist[shard][digit], digit == first ? __popcll(votes) : 1u);
      }
    } else {
'''+''.join('  '+l for l in x[b:c].splitlines(True))+'''    }
'''+x[c:d]+'''    if constexpr (items > 0) {
#pragma unroll
      for (uint32_t j=0; j<items; ++j) {
        const uint32_t i = tx + j*threads;
        const uint64_t eq = __ballot(i < size && resident[j] == cutoff);
        const uint64_t gt = __ballot(i < size && resident[j] > cutoff);
        if (tx % warpSize == 0 && i < size) {
          const auto w = i / 32;
          smem.bits[w] = uint32_t(eq);
          smem.bits[w+1] = eq >> 32;
          smem.greater[w] = uint32_t(gt);
          smem.greater[w+1] = gt >> 32;
        }
      }
    } else {
'''+''.join('  '+l for l in x[d:e].splitlines(True))+'''    }
'''+x[e:f]+'''  if (narrow && length - uint32_t(out[3]) <= ITEMS*TopKConfig::kBlockSize)
    repair_impl<true, ITEMS>(in, out, length, offset, smem);
  else '''.replace('ITEMS',str(n))+x[f:].lstrip()

def registers(x):
    ref=Path('../topk-v2-select/src/s19.cu').read_text()
    def region(t):
        a=t.index('    // Phase 1: load full vectors + build histogram')
        return a,t.index('    // Phase 2:',a)
    i,j=region(ref)
    a,b=region(x)
    return x[:a]+ref[i:j]+x[b:]

current('v0','p0 cache 12 values per lane',cache(p0,12))
current('v1','p0 cache 16 values per lane',cache(p0,16))
current('v2','p0 short rows s19 reduction',registers(p0))
current('v3','v2 cache 12 values per lane',cache(registers(p0),12))
current('v4','p0 unrolled vector radix',p0.replace('    for (uint32_t i = head + 4 * tx;', '#pragma unroll 2\n    for (uint32_t i = head + 4 * tx;'))
current('v5','p0 direct increments for final radix digit only',p0.replace('        // Merge the lane-zero digit', '''        if (narrow && shift == 0) {
          if (delta <= limit) atomicAdd(&smem.hist[shard][digit], 1u);
          continue;
        }
        // Merge the lane-zero digit'''))

def tentative(x, prove=False, merge=False):
    x=x.replace('    uint32_t repair_hint;', '    uint32_t repair_hint;\n    uint32_t trial_count;')
    a=x.index('      smem->count_gt = 0;',x.index('struct TopKStreaming'))
    b=x.index('          else atomicAdd(&smem->histogram[bin], 1);',a)
    c=x.index('\n',b)
    d=x.index('    if (find_threshold<',c)
    e=x.index('      if (!track || !equal)',d)
    code='''          else {
            atomicAdd(&smem->histogram[bin], 1);
            if (bin > hot) {
              // Tentative slots are overwritten on fallback.
              const auto pos = atomicAdd(&smem->trial_count, 1u);
              if (pos < problem.topk) problem.emit(pos, idx);
            }
          }'''
    if merge:
        code=code.replace('              const auto pos = atomicAdd(&smem->trial_count, 1u);','''              const uint64_t active = __ballot(1);
              const uint32_t leader = __ffsll(static_cast<unsigned long long>(active))-1;
              const uint32_t lane = tx % 64;
              uint32_t start = 0;
              if (lane == leader) start = atomicAdd(&smem->trial_count, __popcll(active));
              const auto pos = __shfl(start, leader, 64) + __popcll(active & ((1ull << lane)-1));''')
    test='''    if (smem->trial_count == problem.topk) return;
'''
    if prove:
        test+='''    const bool known = track && equal && smem->trial_count < problem.topk &&
                       smem->histogram[hot] > kMaxNumTie;
    if (known && tx == 0) {
      problem.out[0] = -2;
      problem.out[1] = (hot << 12) | (problem.topk - smem->trial_count);
    }
    __syncthreads();
    if (known || find_threshold<kExactLowIdx>(problem.topk, problem.seq_len - left_skip, smem, problem.out)) {
'''
    else:
        test+=x[d:e]
    return x[:a]+'      smem->trial_count = 0;\n'+x[a:b]+code+x[c:d]+test+x[e:]

def controls(x):
    return x.replace("    } else if(mode=='D' || mode=='J'){", """    } else if(mode=='X' || mode=='Y') {
      // A misleading adjacent sample. X: many better values, Y: no overflow.
      for(int i=0;i<n;i++) {
        x[i]=mode=='X' ? 1.f : float(int((uint32_t(i)*77471u+uint32_t(r)*997u)&131071u)-65536);
      }
      x[n/2]=x[n/2+1]=-70000.f;
      std::vector<int> v(n);
      std::iota(v.begin(),v.end(),0);
      std::partial_sort(v.begin(),v.begin()+k,v.end(),[&](int a,int b){
        return x[a]>x[b] || (x[a]==x[b] && a<b);
      });
      std::sort(v.begin(),v.begin()+k);
      std::copy_n(v.begin(),k,dst);
    } else if(mode=='D' || mode=='J'){""").replace('int count=strchr("FSMRTPU",mode)','int count=strchr("FSMRTPUY",mode)').replace("||mode=='J') count=rows;","||mode=='J'||mode=='X') count=rows;")

v2=controls(registers(p0))
current('t0','v2 tentative winners only when raw neighbors agree',tentative(v2))
current('t1','t0 prove dominant threshold',tentative(v2,True))
current('t2','t0 wave reservations',tentative(v2,False,True))
current('t3','t1 wave reservations',tentative(v2,True,True))
def guard(x):
    # Probe a third position well away from the adjacent pair.
    return x.replace('    const bool track = hot == extract_coarse_bin<kHistBits, true>(problem.in[mid+1]);','''    const bool track = hot == extract_coarse_bin<kHistBits, true>(problem.in[mid+1]) &&
                       hot == extract_coarse_bin<kHistBits, true>(problem.in[mid / 2]);''')
current('t4','t1 check a distant bucket',guard(tentative(v2,True)))
current('t5','t3 check a distant bucket',guard(tentative(v2,True,True)))

def majority(x):
    a=x.index('    const auto mid =',x.index('struct TopKStreaming'))
    b=x.index('    if (track && !equal)',a)
    return x[:a]+'''    const auto step = (problem.seq_len - left_skip) / 4;
    const auto i1 = left_skip + step, i2 = left_skip + 2*step, i3 = left_skip + 3*step;
    const auto b1 = extract_coarse_bin<kHistBits,true>(problem.in[i1]);
    const auto b2 = extract_coarse_bin<kHistBits,true>(problem.in[i2]);
    const auto b3 = extract_coarse_bin<kHistBits,true>(problem.in[i3]);
    const bool track = b1 == b2 || b1 == b3 || b2 == b3;
    const auto mid = b2 == b1 || b2 == b3 ? i2 : i1;
    const auto sample = problem.in[mid];
    const auto hot = mid == i2 ? b2 : b1;
    uint32_t lo = left_skip, hi = problem.seq_len;
    uint32_t hits = 0;
    const bool equal = __float_as_uint(sample) == __float_as_uint(problem.in[mid+1]);
'''+x[b:]

def bounded(x):
    return x.replace('    uint32_t trial_count;', '''    uint32_t trial_count;
    uint32_t abandon;''').replace('      smem->trial_count = 0;', '''      smem->trial_count = 0;
      smem->abandon = 0;''').replace('    if (track && !equal)', '''    uint32_t reserved = 0;
    if (track && !equal)''').replace('            if (bin > hot) {','            if (bin > hot && reserved++ < 4) {').replace('''    __syncthreads();
    if (smem->trial_count == problem.topk) return;
    const bool known = track''','''    if (reserved > 4) atomicExch(&smem->abandon, 1u);
    __syncthreads();
    if (!smem->abandon && smem->trial_count == problem.topk) return;
    const bool known = !smem->abandon && track''')

def proven(x):
    return x.replace('  // A normal bucket spans', '''  // At least K copies of the pivot survived. Fewer than K other
  // values remain in this single tile, so the pivot is the exact cutoff.
  const bool proven = skip != 0 && length < 2*k;
  if (proven) threshold = extract_exact_bin<true>(in[split - 1]);
  // A normal bucket spans''').replace('for (int shift = narrow ? 9 : 27;', 'for (int shift = proven ? -1 : narrow ? 9 : 27;').replace('    uint32_t before = both.before & 65535u;', '''    if (proven) ties_left = k - (both.total >> 16);
    uint32_t before = both.before & 65535u;''')

def poisoned(x):
    return x.replace("mode=='X' || mode=='Y'", "mode=='X' || mode=='Y' || mode=='K'").replace("      x[n/2]=x[n/2+1]=-70000.f;", """      x[n/2]=x[n/2+1]=-70000.f;
      if(mode=='K'){
        for(int j=1;j<=3;j++) x[j*(n/4)]=x[j*(n/4)+1]=-70000.f;
      }""").replace('strchr("FSMRTPUY",mode)','strchr("FSMRTPUYK",mode)')

t=poisoned(tentative(v2,True))
m=majority(t)
current('m0','t1 three separated samples',m)
current('m1','m0 bounded reservations',bounded(m))
current('m2','m1 cutoff proven by compacted length',proven(bounded(m)))
current('m3','m0 cutoff proven by compacted length',proven(m))
current('m4','t4 cutoff proven by compacted length',proven(guard(t)))
current('m5','m4 bounded reservations',bounded(proven(guard(t))))

def probe(x,stride):
    return x.replace('    const bool track = b1 == b2 || b1 == b3 || b2 == b3;', '    const bool pair = b1 == b2 || b1 == b3 || b2 == b3;').replace('    const auto hot = mid == i2 ? b2 : b1;', '''    const auto hot = mid == i2 ? b2 : b1;
    // Every wave votes on the same 64 positions, so the branch is block uniform.
    const uint32_t probe_idx = left_skip + (tx % 64) * STRIDE;
    const auto vote = extract_coarse_bin<kHistBits,true>(problem.in[probe_idx]) == hot;
    const bool track = pair && __popcll(__ballot(vote)) >= 16;'''.replace('STRIDE',stride))

def first(x):
    x=x.replace('    alignas(128) uint32_t count_eq;', '    alignas(128) uint32_t count_eq;\n    uint32_t count_above;').replace('        smem->threshold_bin = tx * kItems + i;', '        smem->threshold_bin = tx * kItems + i;\n        smem->count_above = above;')
    a=x.index('    const auto step =',x.index('struct TopKStreaming'))
    b=x.index('    } else {\n      for_each_input',a)
    c=x.index('    // Phase 3:',b)
    return x[:a]+'''    const auto candidate = extract_coarse_bin<kHistBits,true>(problem.in[left_skip]);
    const auto stash = [&](uint32_t bin, uint32_t idx) {
      const auto pos = atomicAdd(&smem->histogram[bin], 1u);
      if (bin == candidate && pos < problem.topk) problem.emit(pos, idx);
    };
'''+x[a:b].replace('else atomicAdd(&smem->histogram[bin], 1);','else stash(bin,idx);')+x[b:c]+'''    const bool complete = track && candidate != hot && candidate == smem->threshold_bin &&
                          smem->count_above == 0 && smem->histogram[candidate] == problem.topk;
    __syncthreads();
    if (complete) return;
'''+x[c:]

def special(x):
    return proven(x).replace('const bool proven = skip != 0','const bool proven = !narrow && skip != 0')

first64=probe(m,'1u')
scattered=probe(m,'((problem.seq_len - left_skip) / 64)')
stash=first(majority(poisoned(v2)))
current('n0','m0 require 16 out of 64 probes',scattered)
current('n1','n0 contiguous probes',first64)
current('n2','n0 full-key shortcut only',special(scattered))
current('n3','v2 majority and first bucket scratch',stash)
current('n4','n3 full-key shortcut only',special(stash))
current('n5','n4 contiguous vote',probe(special(stash),'1u'))

def small(x):
    a=x.index('SGL_DEVICE void repair_exact(')
    b=x.index('  const uint32_t bin =',a)
    return x[:a]+'''// The compacted row contains at least K copies of in[split - 1].
// With < 2K total entries, no other key can occupy rank K.
SGL_DEVICE void repair_small(const float* in, int32_t* out, uint32_t length, int32_t offset,
                             uint32_t split, uint32_t skip, RepairSmem& smem) {
  constexpr uint32_t k = TopKConfig::kMaxTopK;
  const auto cutoff = extract_exact_bin<true>(in[split-1]);
  const auto tx = threadIdx.x;
  uint32_t gt = 0, eq = 0;
#pragma unroll
  for (uint32_t j=0;j<4;++j) {
    const uint32_t i = tx*4+j;
    if (i < length) {
      const auto key = extract_exact_bin<true>(in[i < split ? i : i+skip]);
      gt |= (key > cutoff) << j;
      eq |= (key == cutoff) << j;
    }
  }
  const auto both = block_rank(__popc(eq) + (__popc(gt) << 16),smem.sums);
  const uint32_t quota = k - (both.total >> 16);
  uint32_t before = both.before & 65535u;
  uint32_t pos = (both.before >> 16) + min(quota,before);
#pragma unroll
  for (uint32_t j=0;j<4;++j) {
    const uint32_t i = tx*4+j;
    const bool tied = (eq >> j) & 1u;
    if (((gt >> j) & 1u) || (tied && before < quota))
      out[pos++] = offset + static_cast<int32_t>(i < split ? i : i+skip);
    before += tied;
  }
}

'''+x[a:b]+'''  const uint32_t skip = out[3];
  if (skip && length - skip < 2*TopKConfig::kMaxTopK) {
    repair_small(in, out, length - skip, offset, out[2], skip, smem);
    return;
  }
'''+x[b:]

def sparse(x):
    return x.replace('    const auto vote = extract_coarse_bin<kHistBits,true>(problem.in[probe_idx]) == hot;', '''    const auto vote = __float_as_uint(problem.in[probe_idx]) == __float_as_uint(sample);''').replace('    const bool track = pair && __popcll(__ballot(vote)) >= 16;', '''    const bool track = pair && (__popcll(__ballot(vote)) >= 16 ||
        __float_as_uint(sample) != __float_as_uint(problem.in[mid+1]));''')

def offset_probe(x):
    return x.replace('left_skip + (tx % 64) * ((problem.seq_len - left_skip) / 64)', 'left_skip + ((2*(tx % 64) + 1) * ((problem.seq_len - left_skip) / 128))')

current('e0','n0 separate proven cutoff for compact rows',small(scattered))
current('e1','n0 sample in the center of each interval',offset_probe(scattered))
current('e2','e1 check raw value popularity',sparse(offset_probe(scattered)))
current('e3','e1 separate proven cutoff',small(offset_probe(scattered)))
current('e4','n3 vote on separated probe bins',probe(stash,'((problem.seq_len - left_skip) / 64)'))
current('e5','e4 separate proven cutoff',small(probe(stash,'((problem.seq_len - left_skip) / 64)')))

def extended(x):
    return x.replace("    } else if(mode=='X' ||", """    } else if(strchr("QVINW",mode)) {
      if (mode=='Q' || mode=='W') {
        if (mode=='Q') {
          std::fill_n(x,2045,1.f);
          for(int j=1;j<=3;j++) x[j*(n/4)]=1.f;
        } else {
          std::fill_n(x,2046,1.f);
          x[n/2]=x[n/2+1]=1.f;
        }
      } else if(mode=='I') {
        std::fill(x+n/2, x+n, 1.f);
      } else {
        for(int i=0;i<n;i++) {
          uint32_t u=uint32_t(i)*77471u+uint32_t(r)*997u;
          if (mode=='V') x[i]=float(int(u&131071u)-65536);
          else {
            u ^= u>>16; u*=0x7feb352du; u^=u>>15; u*=0x846ca68bu; u^=u>>16;
            x[i]=float(int(u >> 8)-8388608)*0x1p-23f;
          }
        }
        if(mode=='V') for(int j=1;j<=3;j++) x[j*(n/4)]=-INFINITY;
      }
      std::vector<int> v(n);
      std::iota(v.begin(),v.end(),0);
      std::partial_sort(v.begin(),v.begin()+k,v.end(),[&](int a,int b){
        return x[a]>x[b] || (x[a]==x[b] && a<b);
      });
      std::sort(v.begin(),v.begin()+k);
      std::copy_n(v.begin(),k,dst);
    } else if(mode=='X' ||""").replace('strchr("FSMRTPUYK",mode)','strchr("FSMRTPUYKQVNW",mode)').replace("||mode=='X') count=rows;","||mode=='X'||mode=='I') count=rows;")

def wavepick(x, two=False, choose=False):
    a=x.index('    const auto step =',x.index('struct TopKStreaming'))
    b=x.index('    uint32_t lo = left_skip,',a)
    c=x.index('    if (track && !equal)',b)
    head='''    // All waves see the same 64 probes. Reuse a sampled score and its
    // actual position as the anchor. Only bitwise equality certifies a run.
    const auto pitch = (problem.seq_len - left_skip) / 128;
    const uint32_t idx = left_skip + (2*(tx % 64)+1)*pitch;
    const auto value = problem.in[idx];
    const auto key = extract_coarse_bin<kHistBits,true>(value);
    const auto primary = __shfl(key,31,64);
    const uint64_t votes = __ballot(primary == key);
'''
    if two or choose:
        head+='''    const auto second_lane = __ffsll(static_cast<unsigned long long>(~votes) | (1ull<<63))-1;
    const auto secondary = __shfl(key,second_lane,64);
    const auto n1 = __popcll(votes);
    const auto n2 = __popcll(__ballot(key == secondary && secondary != primary));
    const auto anchor = n1 >= n2 ? 31 : second_lane;
    const auto other = n1 >= n2 ? secondary : primary;
    const auto hot = n1 >= n2 ? primary : secondary;
    const bool track = max(n1,n2) >= 16;
'''
    else:
        head+='''    const auto anchor = 31;
    const auto hot = primary;
    const bool track = __popcll(votes) >= 16;
'''
    head+='''    const auto mid = __shfl(idx,anchor,64);
    const auto sample = __shfl(value,anchor,64);
'''
    branch='''    if (min(n1,n2) >= 8) {
      uint32_t hits2 = 0;
      for_each_input(problem.in, problem.seq_len, [&](float val, uint32_t idx) {
        if (idx < left_skip) return;
        const auto bin = extract_coarse_bin<kHistBits,true>(val);
        if (bin == hot) ++hits;
        else if (bin == other) ++hits2;
        else atomicAdd(&smem->histogram[bin],1u);
      });
      if (hits) atomicAdd(&smem->histogram[hot],hits);
      if (hits2) atomicAdd(&smem->histogram[other],hits2);
    } else '''
    if two:
        x=x.replace('    const bool equal = __float_as_uint(sample)', '    const bool equal = min(n1,n2) < 8 && __float_as_uint(sample)')
        c=x.index('    if (track && !equal)',b)
    return x[:a]+head+x[b:c]+(branch+x[c:].lstrip() if two else x[c:])

e=extended(small(scattered))
f0=wavepick(e)
f1=wavepick(e,choose=True)
f2=wavepick(e,two=True)
current('f0','e0 use wave anchor instead of quarter samples',f0)
current('f1','f0 choose larger of two sample groups',f1)
current('f2','f1 local counts for two heavy bins',f2)
current('f3','f2 last heavy bin occurrence as second sample',f2.replace('__ffsll(static_cast<unsigned long long>(~votes) | (1ull<<63))-1','63-__clzll(static_cast<unsigned long long>(~votes) | 1ull)'))
current('f4','f0 sample upper center',f0.replace('key,31,64','key,32,64').replace('anchor = 31','anchor = 32'))

j0=wavepick(extended(small(probe(stash,'((problem.seq_len - left_skip) / 64)'))),two=True)
j0=j0.replace('const bool complete = track && candidate', 'const bool complete = min(n1,n2) < 8 && track && candidate')
def direct_first(x):
    a=x.index('    const auto stash =')
    b=x.index('    // Every wave',a) if '    // Every wave' in x[a:] else x.index('    // All waves',a)
    # Only candidate-bin updates need a return value from atomicAdd.
    return x[:a]+'''    const auto stash = [&](uint32_t bin, uint32_t idx) {
      if (bin == candidate) {
        const auto pos = atomicAdd(&smem->histogram[bin],1u);
        if (pos < problem.topk) problem.emit(pos,idx);
      } else atomicAdd(&smem->histogram[bin],1u);
    };
'''+x[b:]

def first_raw(x):
    return x.replace('          const auto bin = extract_coarse_bin<kHistBits, kExactLowIdx>(val);\n          if (bin == hot)', '''          const auto bin = __float_as_uint(val) == __float_as_uint(problem.in[left_skip])
                         ? candidate : extract_coarse_bin<kHistBits, kExactLowIdx>(val);
          if (bin == hot)''')

def coarse(x):
    a=x.index('    } else if (track && !equal) {')
    b=x.index('    } else if (track) {',a)
    return x[:a]+'''    } else if (track && !equal && ((hot > 0x040 && hot < 0x7c0) || (hot > 0x840 && hot < 0xfbf))) {
      const uint32_t open = hot < 0x800;
      const auto lower = __uint_as_float(__float_as_uint(coarse_bin_lower_bound<kHistBits>(hot)) - open);
      const auto upper = __uint_as_float(__float_as_uint(coarse_bin_lower_bound<kHistBits>(hot+1)) - open);
      for_each_input(problem.in, problem.seq_len, [&](float val, uint32_t idx) {
        if (idx < left_skip) return;
        if (val >= lower && val < upper) ++hits;
        else stash(extract_coarse_bin<kHistBits, true>(val),idx);
      });
      if (hits) atomicAdd(&smem->histogram[hot],hits);
'''+x[a:]

def smaller(x):
    # Reuse the same 32 probes in both logical halves. Divide vote counts by two.
    return x.replace('const auto pitch = (problem.seq_len - left_skip) / 128;', 'const auto pitch = (problem.seq_len - left_skip) / 64;').replace(' + (2*(tx % 64)+1)*pitch',' + (2*(tx % 32)+1)*pitch').replace('const auto primary = __shfl(key,31,64);','const auto primary = __shfl(key,15,64);').replace('const auto anchor = n1 >= n2 ? 31 :', 'const auto anchor = n1 >= n2 ? 15 :')

current('j0','f2 store only first coarse bin via histogram',j0)
current('j1','j0 request slot only for first bin',direct_first(j0))
current('j2','j0 compare first score before conversion',first_raw(j0))
current('j3','j0 FP32 hot bucket for variable values',coarse(j0))
current('j4','j0 32 distinct probes',smaller(j0))
current('j5','j3 32 distinct probes',smaller(coarse(j0)))

def rank_once(x):
    return x.replace('SGL_DEVICE BlockRank block_rank(','''// Repair has a block barrier between reading sums and the next rank:
 // after publishing each radix digit, or after filling the next tile.
template<bool reuse_immediately = true>
SGL_DEVICE BlockRank block_rank(''').replace('  __syncthreads();\n  const auto prior = __shfl(prefix,','  if constexpr (reuse_immediately) __syncthreads();\n  const auto prior = __shfl(prefix,').replace('block_rank(count, smem.sums)', 'block_rank<false>(count, smem.sums)').replace('block_rank(__popc(eq)', 'block_rank<false>(__popc(eq)')

def metadata(x):
    return x.replace('  // Finish reading metadata before any wave writes the output.\n  __syncthreads();','  // The first histogram-clear barrier precedes any output store.')

def mark(x):
    return x.replace('  __shared__ bool marked;\n  static_assert(sizeof(smem) + sizeof(marked) <= 27392);','  static_assert(sizeof(smem) <= 27392);').replace('''      if (threadIdx.x == 0) marked = out[0] == -2;
      __syncthreads();
      const bool repair = marked;
      __syncthreads();
      if (!repair) continue;''','''      // The selector finished on this stream. Repair reads the marker
      // before the first rank or histogram barrier, both precede stores.
      if (out[0] != -2) continue;''')

def single(x):
    a=x.index('  for (uint32_t i = blockIdx.x; i < (scan ? rows : count);')
    b=x.index('\n}\n#endif',a)
    return x[:a]+x[a:b].replace('  for (uint32_t i = blockIdx.x; i < (scan ? rows : count); i += gridDim.x) {','''  // One block per input row, and queue length cannot exceed rows.
  const uint32_t i = blockIdx.x;
  if (i < (scan ? rows : count)) {''').replace('continue;', 'return;')+x[b:]

j2=first_raw(j0)
k0=rank_once(j2)
k1=metadata(k0)
k2=mark(k1)
k3=single(k2)
current('k0','j2 omit post-rank barrier in repair',k0)
current('k1','k0 use first histogram barrier for metadata',k1)
current('k2','k1 block-uniform marker read',k2)
current('k3','k2 remove persistent row loop',k3)
current('k4','k3 specialize variable normal bucket',coarse(k3))
current('k5','k3 no speculative counter, 32 probes',smaller(k3))

def short_modes(x):
    return x.replace("mode=='R'?8188:mode=='T'?16380", 'strchr("RA",mode)?8188:strchr("TO",mode)?16380').replace("} else if(mode=='U') {", '} else if(strchr("UAO",mode)) {').replace('int count=strchr("FSMRTPUYKQVNW",mode)','int count=strchr("FSMRTPUYKQVNWAO",mode)')

def sparse_first(x,pred='candidate > hot'):
    a=x.index('    } else if (track) {',x.index('struct TopKStreaming'))
    b=x.index('    } else {\n      for_each_input',a)
    branch=x[a:b].replace('} else if (track) {','} else if (track && sparse_winners) {').replace('''          if (idx < mid) lo = max(lo, idx + 1);
          else hi = min(hi, idx);
''','')
    return (x[:a]+branch+x[a:]).replace('    const bool equal = min(n1,n2)', '    const bool sparse_winners = '+pred+';\n    const bool equal = min(n1,n2)').replace('      if (!track || !equal) {','      if (!track || !equal || sparse_winners) {')

def hot_reg(x,check):
    a=x.index('    const auto pivot =',x.index('struct TopKRegister'))
    b=x.index('    uint32_t hits =',a)
    return x[:b]+'''    const bool aggregate = CHECK;
'''.replace('CHECK',check)+x[b:].replace('      if (bin == hot) ++hits;', '      if (aggregate && bin == hot) ++hits;',1).replace('''    const auto total = warp::reduce_sum(hits);
    if (tx % kWarpSize == 0) atomicAdd(&smem->histogram[hot], total);''','''    if (aggregate) {
      const auto total = warp::reduce_sum(hits);
      if (tx % kWarpSize == 0) atomicAdd(&smem->histogram[hot], total);
    }''',1)

j=short_modes(coarse(j2))
z0=sparse_first(j)
z1=sparse_first(j,'candidate > hot && __float_as_uint(problem.in[left_skip]) == __float_as_uint(problem.in[problem.seq_len-1])')
z2=hot_reg(z0,'hot == extract_coarse_bin<kHistBits,true>(problem.in[left_skip + (problem.seq_len-left_skip)/2 + 1])')
z3=hot_reg(z0,'__popcll(__ballot(hot == extract_coarse_bin<kHistBits,true>(problem.in[left_skip + tx%64]))) >= 16')
current('z0','j2 normal cutoff plus high first score branch',z0)
current('z1','z0 require same high score at both ends',z1)
current('z2','z0 register path adjacent gate',z2)
current('z3','z0 register path 64 contiguous votes',z3)
current('z4','j2 normal cutoff and 32 probes',smaller(j))
current('z5','z2 32 streaming probes',smaller(z2))

def rank_collect(x):
    a=x.index('    const auto v_hi =',x.index('    // Phase 3: collect raw indices.'))
    b=x.index('    // Phase 4: Handle ties.',a)
    return x[:a]+'''    // Count both classes before writing. Each count fits in 16 bits
    // for Register2/4 and at most 17 local items fit in a lane mask.
    static_assert(kMaxSeqLen < 65536 && kLocalVecs*kVecSize < 32);
    uint32_t gt=0, eq=0;
    const auto classify = [&](float val, uint32_t idx, uint32_t slot) {
      if (idx < left_skip) return;
      const auto bin = extract_coarse_bin<kHistBits,true>(val);
      gt |= uint32_t(bin > threshold_bin) << slot;
      eq |= uint32_t(bin == threshold_bin) << slot;
    };
#pragma unroll
    for (uint32_t i=0; i<kLocalVecs; ++i) {
      const auto vi=tx+kBlockSize*i;
      if (vi >= num_full) break;
#pragma unroll
      for (uint32_t j=0; j<kVecSize; ++j)
        classify(local_vecs[i][j],vi*kVecSize+j,i*kVecSize+j);
    }
    const auto idx=tail_start + tx - (kBlockSize - tail);
    if (tx >= kBlockSize-tail) classify(problem.in[idx],idx,kLocalVecs*kVecSize);
    const auto groups=block_rank(__popc(gt) + (__popc(eq)<<16),smem->warp_sum);
    uint32_t above=groups.before & 65535u, same=groups.before >> 16;
    if (tx == 0) {
      smem->count_gt = groups.total & 65535u;
      smem->count_eq = groups.total >> 16;
    }
    const auto scatter = [&](float val, uint32_t idx, uint32_t slot) {
      if ((gt>>slot)&1u) problem.emit(above++,idx);
      if ((eq>>slot)&1u) smem->tie.values[same++]={val,idx};
    };
#pragma unroll
    for (uint32_t i=0; i<kLocalVecs; ++i) {
      const auto vi=tx+kBlockSize*i;
      if (vi >= num_full) break;
#pragma unroll
      for (uint32_t j=0; j<kVecSize; ++j)
        scatter(local_vecs[i][j],vi*kVecSize+j,i*kVecSize+j);
    }
    if (tx >= kBlockSize-tail) scatter(problem.in[idx],idx,kLocalVecs*kVecSize);

'''+x[b:]

def reg_branch(x):
    a=x.index('  template <bool kUsePDL, bool kExactLowIdx = false>',x.index('struct TopKRegister'))
    b=x.index('struct TopKStreaming',a)
    body=x[a:b].replace('bool kExactLowIdx = false>','bool kExactLowIdx, bool aggregate>').replace('      if (bin == hot) ++hits;', '      if (aggregate && bin == hot) ++hits;').replace('    if (tx % kWarpSize == 0) atomicAdd(&smem->histogram[hot], total);','    if (aggregate && tx % kWarpSize == 0) atomicAdd(&smem->histogram[hot], total);')
    a2=x.index('  if (problem.seq_len <= Register2::kMaxSeqLen) {')
    b2=x.index('    Streaming::forward',a2)
    return x[:a]+body+x[b:a2]+'''  if (problem.seq_len <= Register4::kMaxSeqLen) {
    const auto center = rem + seq_len/2;
    const auto common = impl::extract_coarse_bin<12,true>(problem.in[center]);
    const auto probe = impl::extract_coarse_bin<12,true>(problem.in[rem + (threadIdx.x%64)]);
    const bool aggregate = __popcll(__ballot(common == probe)) >= 16;
    if (problem.seq_len <= Register2::kMaxSeqLen) {
      if (aggregate) Register2::forward<kPDL,kExactLowIdx,true>(problem,&smem,rem);
      else Register2::forward<kPDL,kExactLowIdx,false>(problem,&smem,rem);
    } else {
      if (aggregate) Register4::forward<kPDL,kExactLowIdx,true>(problem,&smem,rem);
      else Register4::forward<kPDL,kExactLowIdx,false>(problem,&smem,rem);
    }
  } else {
'''+x[b2:]

y=rank_collect(z1)
current('y0','z1 packed local rank for Register2/4',y)
current('y1','z1 specialize hot and ordinary register loops',reg_branch(z1))
current('y2','y0 specialize hot and ordinary register loops',reg_branch(y))
current('y3','z3 packed local rank for Register2/4',rank_collect(z3))
current('y4','f2 packed local rank for Register2/4',rank_collect(short_modes(f2)))

def emit_small(x,short):
    a=x.index('SGL_DEVICE void emit_sorted(')
    b=x.index('struct RepairSmem',a)
    c=x.index('    impl::emit_sorted(selected',b)
    d=x.index('\n',c)
    func=x[a:b].replace('SGL_DEVICE void emit_sorted(', 'template<uint32_t width>\nSGL_DEVICE void emit_compact(').replace('  constexpr auto span = threads * 32;', '  static_assert(width <= 32);').replace('  uint32_t base = 0;\n  for (uint32_t start = 0; start < length; start += span) {','  {').replace('if (a - start < span) atomicOr(bits + (a - start) / 32, 1u << (a % 32));','atomicOr(bits + a / width, 1u << (a % width));').replace('if (b - start < span) atomicOr(bits + (b - start) / 32, 1u << (b % 32));','atomicOr(bits + b / width, 1u << (b % width));').replace('auto pos = base + rank.before;', 'auto pos = rank.before;').replace('start + 32 * tx','width * tx').replace('    base += rank.total;\n    if (base == TopKConfig::kMaxTopK) break;\n','')
    call=x[c:d]
    make=lambda n: f'    if (seq_len <= {n} * kBlockSize) '+call.strip().replace('emit_sorted(',f'emit_compact<{n}>(')
    lines=[make(w) for w in short]+[call]
    return x[:a]+func+x[a:c]+lines[0]+''.join('\n    else '+l.strip() for l in lines[1:])+x[d:]

def wide_emit(x,words,minimum):
    a=x.index('SGL_DEVICE void emit_sorted(')
    b=x.index('struct RepairSmem',a)
    c=x.index('    impl::emit_sorted(selected',b)
    d=x.index('\n',c)
    func=x[a:b].replace('SGL_DEVICE void emit_sorted(', 'SGL_DEVICE void emit_wide(').replace('  constexpr auto span = threads * 32;',f'  constexpr uint32_t words = {words};\n  constexpr auto span = threads * 32 * words;').replace('    bits[tx] = 0;','''#pragma unroll
    for (uint32_t j=0; j<words; ++j) bits[tx*words+j] = 0;''')
    p=func.index('    auto word = bits[tx];')
    q=func.index('    base += rank.total;',p)
    func=func[:p]+'''    uint32_t local[words], count=0;
#pragma unroll
    for (uint32_t j=0; j<words; ++j) {
      local[j]=bits[tx*words+j];
      count+=__popc(local[j]);
    }
    const auto rank=block_rank(count,bits+threads*words);
    write_bitmap<words>(local,out,offset,start,base+rank.before);
'''+func[q:]
    call=x[c:d].strip()
    return x[:a]+func+x[a:c]+f'    if (seq_len > {minimum}) '+call.replace('emit_sorted','emit_wide')+'\n    else '+call+x[d:]

current('o0','z1 short emit 8 or 16 bits per lane',emit_small(z1,[8,16]))
current('o1','z1 short emit 16 bits per lane',emit_small(z1,[16]))
current('o2','z1 short emit 8,16,32',emit_small(z1,[8,16,32]))
current('o3','z1 long emit 64K',wide_emit(z1,2,32768))
current('o4','z1 long emit 128K',wide_emit(z1,4,65536))
current('o5','z1 long emit 128K at 32K',wide_emit(z1,4,32768))

def combine(x):
    # Insert single-tile specializations before the wide-output dispatch.
    sh=emit_small(x,[8,16])
    wide=wide_emit(x,4,65536)
    a=sh.index('template<uint32_t width>\nSGL_DEVICE void emit_compact')
    b=sh.index('SGL_DEVICE void emit_sorted(',a)
    c=sh.index('    if (seq_len <= 8 * kBlockSize)')
    d=sh.index('    else impl::emit_sorted',c)
    i=wide.index('SGL_DEVICE void emit_wide(')
    j=wide.index('    if (seq_len > 65536) impl::emit_wide')
    return wide[:i]+sh[a:b]+wide[i:j]+sh[c:d]+'    else '+wide[j:].lstrip()

def grouped(x):
    return x.replace('    const auto pitch = (problem.seq_len - left_skip) / 128;\n    const uint32_t idx = left_skip + (2*(tx % 64)+1)*pitch;', '''    const auto pitch = (problem.seq_len - left_skip) / 8;
    const uint32_t idx = left_skip + (2*((tx % 32)/8)+1)*pitch + tx%8;''').replace('key,31,64','key,8,64').replace('n1 >= n2 ? 31 :','n1 >= n2 ? 8 :')

def reg_fp(x):
    a=x.index('    const auto collect =',x.index('struct TopKRegister'))
    b=x.index('        const auto pos = atomicAdd',a)
    c=x.index('    // Phase 4: Handle ties.',b)
    return x[:a]+'''    const bool normal = (threshold_bin > 0x040 && threshold_bin < 0x7c0) ||
                        (threshold_bin > 0x840 && threshold_bin < 0xfbf);
    const uint32_t open = threshold_bin < 0x800;
    const auto lower = __uint_as_float(__float_as_uint(v_lo)-open);
    const auto upper = __uint_as_float(__float_as_uint(v_hi)-open);
    const auto collect = [&](float val, uint32_t idx) {
      if (idx < left_skip) return;
      const auto bin = normal ? 0u : extract_coarse_bin<kHistBits,true>(val);
      if (normal ? val >= upper : bin > threshold_bin) {
'''+x[b:c].replace('kExactLowIdx ? bin == threshold_bin : val >= v_lo','normal ? val >= lower : bin == threshold_bin')+x[c:]

l0=combine(z1)
l1=reg_branch(l0)
l2=grouped(l1)
current('l0','o0 add o4 wide scatter',l0)
current('l1','l0 specialize register loops',l1)
current('l2','l1 four groups of eight probes',l2)
current('l3','l2 FP32 short collect',reg_fp(l2))
current('l4','l0 FP32 short collect',reg_fp(l0))
current('l5','l0 four groups of eight probes',grouped(l0))

def fullword(x):
    return x.replace('    write_bitmap<words>(local,out,offset,start,base+rank.before);','''    uint32_t pos = base + rank.before;
#pragma unroll
    for (uint32_t j=0; j<words; ++j) {
      auto word = local[j];
      const auto begin = start + 32*(tx*words+j);
      if (word == 0xffffffffu && (reinterpret_cast<uintptr_t>(out+pos) & 15u)==0) {
#pragma unroll
        for (uint32_t k=0; k<32; k+=4) {
          const int32_t v = offset + static_cast<int32_t>(begin+k);
          *reinterpret_cast<int4*>(out+pos+k) = make_int4(v,v+1,v+2,v+3);
        }
        pos += 32;
      } else {
        while (word) {
          out[pos++] = offset + static_cast<int32_t>(begin + __ffs(word) - 1);
          word &= word-1;
        }
      }
    }''')

def packed_short(x):
    # The 16K path has enough LDS for byte flags. Two adjacent flags
    # cannot race even if two threads own consecutive selected columns.
    a=x.index('  const uint32_t a = selected',x.index('SGL_DEVICE void emit_compact'))
    b=x.index('SGL_DEVICE void emit_wide',a)
    return x[:a]+'''  auto* flags = reinterpret_cast<unsigned char*>(bits);
  const uint32_t a = selected[tx] - offset, b = selected[tx+threads] - offset;
#pragma unroll
  for (uint32_t j=0; j<width/4; ++j) bits[tx*(width/4)+j]=0;
  __syncthreads();
  flags[a]=1;
  flags[b]=1;
  __syncthreads();
  uint32_t word=0;
#pragma unroll
  for (uint32_t j=0; j<width/4; ++j) {
    const auto v=bits[tx*(width/4)+j];
    word |= (((v*0x1020408u)>>24)&15u) << (4*j);
  }
  const auto rank = block_rank(__popc(word),bits+threads*(width/4));
  auto pos=rank.before;
  while(word) {
    out[pos++]=offset+static_cast<int32_t>(width*tx + __ffs(word)-1);
    word &= word-1;
  }
}

'''+x[b:]

def fast_rank(x):
    # For compact rows all shared reads of sums are followed by kernel exit.
    a=x.index('SGL_DEVICE void emit_compact')
    b=x.index('SGL_DEVICE void emit_wide',a)
    return x[:a]+x[a:b].replace('block_rank(__popc(word)','block_rank<false>(__popc(word)')+x[b:]

def narrow_lanes(x):
    # Use 8-bit terms for each half of a 16-bit word, two writers per lane.
    a=x.index('    auto word = bits[tx];',x.index('SGL_DEVICE void emit_compact'))
    b=x.index('SGL_DEVICE void emit_wide',a)
    return x[:a]+'''    auto word = bits[tx];
    const auto rank = block_rank(__popc(word), bits+threads);
    auto pos=rank.before;
    while(word) {
      out[pos++]=offset+static_cast<int32_t>(width*tx + __ffs(word)-1);
      word &= word-1;
      if (word) {
        out[pos++]=offset+static_cast<int32_t>(width*tx + __ffs(word)-1);
        word &= word-1;
      }
    }
  }
}

'''+x[b:]

current('h0','l2 vector stores for dense wide words',fullword(l2))
current('h2','l2 short byte flags',packed_short(l2))
current('h3','l2 unroll short write pairs',narrow_lanes(l2))
current('h4','l2 avoid trailing short rank barrier',fast_rank(rank_once(l2)).replace('block_rank<false>(count, smem.sums)','block_rank(count, smem.sums)').replace('block_rank<false>(__popc(eq)','block_rank(__popc(eq)'))
current('h5','l2 four probes per group',l2.replace('const auto pitch = (problem.seq_len - left_skip) / 8;', 'const auto pitch = (problem.seq_len - left_skip) / 16;').replace('((tx % 32)/8)+1)*pitch + tx%8','((tx % 32)/4)+1)*pitch + tx%4'))

def short_bitmap(x,mode=0):
    # Register rows use an implicit ordered destination. Width <=16 leaves
    # the high bits clear, so -2 cannot alias a valid bitmap marker.
    x=x.replace('    out[pos] = static_cast<int32_t>(raw_idx) + bias;', '''    if (seq_len <= 16384) {
      const uint32_t shift = seq_len <= 8192 ? 3 : 4;
      const uint32_t mask = (1u << shift)-1;
      atomicOr(reinterpret_cast<uint32_t*>(out) + (raw_idx >> shift), 1u << (raw_idx & mask));
    } else {
      out[pos] = static_cast<int32_t>(raw_idx) + bias;
    }''')
    a=x.index('    {\n      Smem::kHistVec',x.index('struct TopKRegister'))
    x=x[:a]+'''    // One LDS word per thread. Initialization shares the histogram barrier.
    problem.out[tx]=0;
'''+x[a:]
    # Avoid reserving slots when the destination already encodes order.
    if mode>=1:
        a=x.index('    const auto collect =',x.index('struct TopKRegister'))
        b=x.index('    // Phase 4: Handle ties.',a)
        x=x[:a]+'''    if (tx==0) smem->count_gt = smem->count_above;
'''+x[a:b].replace('''        const auto pos = atomicAdd(&smem->count_gt, 1);
        if (pos < topk) [[likely]]
          problem.emit(pos, idx);''','''        problem.emit(0, idx);''')+x[b:]
    if mode>=2:
        x=x.replace('    uint32_t count_above;', '    uint32_t count_above;\n    uint32_t bucket_size;')
        x=x.replace('        smem->count_above = above;','        smem->count_above = above;\n        smem->bucket_size = orig[i];')
        a=x.index('    if (tx==0) smem->count_gt = smem->count_above;')
        b=x.index('    // Phase 4: Handle ties.',a)
        x=x[:a]+'''    const bool take_all = smem->count_above + smem->bucket_size == topk;
'''+x[a:b].replace('''        const auto count_eq = atomicAdd(&smem->count_eq, 1);''','''        if (take_all) {
          problem.emit(0,idx);
          return;
        }
        const auto count_eq = atomicAdd(&smem->count_eq, 1);''')+'''    if (take_all) return;
'''+x[b:]
    c=x.index('    if (seq_len <= 8 * kBlockSize) impl::emit_compact')
    d=x.index('    else if (seq_len > 65536)',c)
    x=x[:c]+'''    if (problem.seq_len <= Register4::kMaxSeqLen) {
      const uint32_t width = problem.seq_len <= Register2::kMaxSeqLen ? 8 : 16;
      auto word = static_cast<uint32_t>(selected[threadIdx.x]);
      const auto rank = impl::block_rank(__popc(word), reinterpret_cast<uint32_t*>(smem.storage));
      auto pos = rank.before;
      while (word) {
        out[pos++] = problem.bias + static_cast<int32_t>(width*threadIdx.x + __ffs(word)-1);
        word &= word-1;
      }
    }
'''+x[d:]
    a=x.index('template<uint32_t width>\nSGL_DEVICE void emit_compact')
    b=x.index('SGL_DEVICE void emit_wide',a)
    return x[:a]+x[b:]

h=fullword(l2)
current('i0','h0 register rows emit directly into ordered bits',short_bitmap(h))
current('i1','i0 reuse count_above instead of atomic reservations',short_bitmap(h,1))
current('i2','i1 bypass fully selected cutoff bucket',short_bitmap(h,2))
current('i3','l2 register rows direct bitmap and full-cutoff bypass',short_bitmap(l2,2))
current('i4','i2 no register mode dispatch',short_bitmap(fullword(grouped(l0)),2))

def retain(x,reload=False):
    # As in s53, keep the first-pass key for each complete load.
    a=x.index('    const auto count_bin =',x.index('struct TopKRegister'))
    b=x.index('    // Phase 4: Handle ties.',a)
    y=x[a:b].replace('count_bin = [&](float val,','count_bin = [&](uint32_t bin,').replace('      const auto bin = extract_coarse_bin<kHistBits, true>(val);\n','')
    y=y.replace('    vec_t local_vecs[kLocalVecs];','    uint32_t saved[kLocalVecs][kVecSize];\n    vec_t local_vecs[kLocalVecs];')
    y=y.replace('''      for (uint32_t j = 0; j < kVecSize; ++j)
        count_bin(local_vecs[i][j], vi * kVecSize + j);''','''      for (uint32_t j = 0; j < kVecSize; ++j) {
        saved[i][j]=extract_coarse_bin<kHistBits,true>(local_vecs[i][j]);
        count_bin(saved[i][j],vi*kVecSize+j);
      }''').replace('count_bin(problem.in[idx], idx);','count_bin(extract_coarse_bin<kHistBits,true>(problem.in[idx]),idx);')
    y=y.replace('collect = [&](float val, uint32_t idx)','collect = [&](float val, uint32_t idx, uint32_t bin)').replace('      const auto bin = kExactLowIdx ? extract_coarse_bin<kHistBits, true>(val) : 0;\n','').replace('collect(local_vecs[i][j], base + j);','collect(local_vecs[i][j], base + j,saved[i][j]);').replace('collect(problem.in[idx], idx);','collect(problem.in[idx],idx,extract_coarse_bin<kHistBits,true>(problem.in[idx]));')
    if reload:
        y=y.replace('smem->tie.values[count_eq] = {val, idx};','smem->tie.values[count_eq] = {problem.in[idx], idx};')
    return x[:a]+y+x[b:]

def combine_limit(x):
    a=x.index('      if (kExactLowIdx ? bin > threshold_bin',x.index('struct TopKRegister'))
    b=x.index('        const auto count_eq =',a)
    return x[:a]+'''      if (bin >= threshold_bin + uint32_t(!take_all)) {
        problem.emit(0, idx);
      } else if (bin == threshold_bin) {
'''+x[b:]

i2=short_bitmap(h,2)
u0=retain(i2)
current('u0','i2 retain full vector bucket ids',u0)
current('u1','i2 saved ids and reload only tie values',retain(i2,True))
current('u2','i2 merge store conditions',combine_limit(i2))
current('u3','u0 merge store conditions',combine_limit(u0))
current('u5','u1 merge store conditions',combine_limit(retain(i2,True)))

def bytemask(x,packed=False):
    # Store 4 bits per aligned float4 in a byte. Tie winners can OR into it in-place.
    a=x.index('      const uint32_t shift = seq_len <= 8192')
    b=x.index('    } else {',a)
    x=x[:a]+'''      const auto bit = (raw_idx >> 2)*8 + (raw_idx & 3);
      atomicOr(reinterpret_cast<uint32_t*>(out) + (bit >> 5), 1u << (bit & 31));
'''+x[b:]
    x=x.replace('    // One LDS word per thread. Initialization shares the histogram barrier.\n    problem.out[tx]=0;\n','')
    a=x.index('    const auto collect =',x.index('struct TopKRegister'))
    b=x.index('    if (take_all) return;',a)
    keep='uint32_t saved[' in x[a-2400:a]
    x=x[:a]+'''    // Each vector has a unique writer, including a partial final vector.
    const uint32_t limit = threshold_bin + uint32_t(!take_all);
    auto bytes = reinterpret_cast<unsigned char*>(problem.out);
#pragma unroll
    for (uint32_t i = 0; i < kLocalVecs; ++i) {
      const auto vi = tx + kBlockSize * i;
      uint32_t mask = 0;
#pragma unroll
      for (uint32_t j = 0; j < kVecSize; ++j) {
        const auto idx = vi * kVecSize + j;
        if (idx < left_skip || idx >= problem.seq_len) continue;
        const auto val = vi < num_full ? local_vecs[i][j] : problem.in[idx];
        const auto bin = '''+('vi < num_full ? saved[i][j] : ' if keep else '')+'''extract_coarse_bin<kHistBits,true>(val);
        mask |= uint32_t(bin >= limit) << j;
        if (!take_all && bin == threshold_bin) {
          const auto slot = atomicAdd(&smem->count_eq, 1);
          smem->tie.values[slot] = {val, idx};
        }
      }
      bytes[vi]=static_cast<unsigned char>(mask);
    }
'''+x[b:]
    a=x.index('      const uint32_t width = problem.seq_len <= Register2')
    b=x.index('      const auto rank =',a)
    x=x[:a]+'''      const bool narrow = problem.seq_len <= Register2::kMaxSeqLen;
      const uint32_t width = narrow ? 8 : 16;
      uint16_t pair;
      __builtin_memcpy(&pair, reinterpret_cast<unsigned char*>(selected)+threadIdx.x*2,2);
      uint32_t word = narrow ? uint32_t(pair) : static_cast<uint32_t>(selected[threadIdx.x]);
'''+('''      word=(word & 0x000f000f) | ((word >> 4) & 0x00f000f0);
      word=(word & 255) | ((word >> 8) & 0xff00);
''' if packed else '')+x[b:]
    if not packed:
        x=x.replace('        out[pos++] = problem.bias + static_cast<int32_t>(width*threadIdx.x + __ffs(word)-1);','''        const auto bit = __ffs(word)-1;
        out[pos++] = problem.bias + static_cast<int32_t>(width*threadIdx.x + (bit/8)*4 + bit%4);''')
    return x

current('ab0','i2 byte per vector with in-place tie merge',bytemask(i2))
current('ab1','u0 byte per vector with in-place tie merge',bytemask(u0))
current('ab2','ab1 pack winner nibbles before rank',bytemask(u0,True))

u3=combine_limit(u0)
def window(x,slots=4096,vector=False,cap=32768):
    # A certified run makes the anchor a lower bound for rank K.
    x=x.replace('  uint32_t hist[kShards][kBins];','''  uint32_t hist[kShards][kBins];
  uint32_t window[SLOTS];
  uint32_t overflow;'''.replace('SLOTS',str(slots)))
    a=x.index('  // A normal bucket spans')
    b=x.index('  // Only normal finite thresholds',a)
    body='''  bool resolved = false;
  if (narrow && skip && length <= CAP) {
    constexpr uint32_t range = SLOTS;
    constexpr uint32_t per_thread = range / threads;
    const auto anchor = extract_exact_bin<true>(in[split-1]);
    if (tx == 0) smem.overflow = 0;
#pragma unroll
    for (uint32_t j=0; j<per_thread; ++j)
      smem.window[tx + j*threads] = 0;
    __syncthreads();
    uint32_t far = 0;
    const auto update = [&](float v) {
      const auto key = extract_exact_bin<true>(v);
      if (key > anchor) {
        const auto delta = key-anchor-1;
        if (delta < range) atomicAdd(&smem.window[delta],1u);
        else ++far;
      }
    };
LOAD
    far = warp::reduce_sum(far);
    if (tx % kWarpSize == 0 && far) atomicAdd(&smem.overflow,far);
    __syncthreads();
    const uint32_t excess = smem.overflow;
    resolved = excess < k;
    if (resolved) {
      uint32_t counts[per_thread], n=0;
#pragma unroll
      for (uint32_t j=0; j<per_thread; ++j) {
        counts[j] = smem.window[range-1-tx*per_thread-j];
        n += counts[j];
      }
      const auto rank = block_rank(n,smem.sums);
      uint32_t before = rank.before+excess;
      // K copies of anchor remain. If all larger scores fit, take the
      // earliest (K - larger) copies using the normal ordered ballot pass.
      if (rank.total + excess < k) {
        threshold = anchor;
        ties_left = k-rank.total-excess;
      } else {
#pragma unroll
        for (uint32_t j=0; j<per_thread; ++j) {
          if (before < k && before+counts[j] >= k) {
            smem.digit = anchor+range-tx*per_thread-j;
            smem.remaining = k-before;
          }
          before += counts[j];
        }
        __syncthreads();
        threshold = smem.digit;
        ties_left = smem.remaining;
      }
    }
  }
  if (!resolved) {
'''.replace('SLOTS',str(slots)).replace('CAP',str(cap)).replace('LOAD','''    if (tx < head) update(in[physical(tx)]);
    if (tx < length-tail) update(in[physical(tail+tx)]);
    for (uint32_t i=head+4*tx; i<tail; i+=4*threads) {
      AlignedVector<float,4> v;
      v.load(in+physical(i));
#pragma unroll
      for (uint32_t j=0; j<4; ++j) update(v[j]);
    }''' if vector else '''    for (uint32_t i=tx; i<length; i+=threads) update(in[physical(i)]);''')
    return x[:a]+body+''.join('  '+line for line in x[a:b].splitlines(True))+'  }\n'+x[b:]

current('ac0','u3 exact histogram above certified anchor',window(u3))
current('ac1','ac0 vector loads for exact histogram',window(u3,4096,True))
current('ac2','ac1 half window with fallback',window(u3,2048,True))

def contiguous(x,vote=False,unroll=True,vector=True):
    a=x.index('template<bool narrow>\nSGL_DEVICE void repair_impl')
    b=x.index('  // A normal bucket spans',a)
    c=x.index('    const auto add =',b)
    d=x.index('    __syncthreads();',c)
    e=x.index('  // Store both masks',d)
    f=x.index('  if (narrow) repair_impl',e)
    prefix=x[a:b].replace('template<bool narrow>\nSGL_DEVICE void repair_impl','SGL_DEVICE void repair_local').replace('  constexpr auto threads','  constexpr bool narrow=true;\n  constexpr auto threads')
    load='''  // Cover 12 consecutive scores per lane, retaining aligned vectors.
  const uint32_t rem = reinterpret_cast<uintptr_t>(in)/sizeof(float) & 3u;
  constexpr uint32_t items = 12;
  const uint32_t start = tx*items;
  float values[items];
#pragma unroll
  for (uint32_t j=0; j<items; j+=4) {
    const auto i=start+j;
    if (i>=rem && i+4<=length+rem) {
      AlignedVector<float,4> v;
      v.load(in+physical(i-rem));
#pragma unroll
      for (int r=0;r<4;++r) values[j+r]=v[r];
    } else {
#pragma unroll
      for (int r=0;r<4;++r) {
        const auto s=i+r-rem;
        values[j+r]=s<length ? in[physical(s)] : -INFINITY;
      }
    }
  }
'''
    if not vector:
        load=load[:load.index('#pragma')]+'''#pragma unroll
  for (uint32_t j=0;j<items;++j) {
    const auto s=start+j-rem;
    values[j]=s<length ? in[physical(s)] : -INFINITY;
  }
'''
    body=x[b:c].replace('#pragma unroll 1','#pragma unroll' if unroll else '#pragma unroll 1')+'''#pragma unroll
    for (int j=0; j<items; ++j) {
      const uint32_t delta=radix_key(values[j])-threshold;
      const uint32_t digit=delta >> shift;
'''+('''      const auto first=__shfl(delta<=limit ? digit : bins,0);
      const auto votes=__ballot(delta<=limit && digit==first);
      if (delta<=limit && (digit!=first || tx%warpSize==0))
        atomicAdd(&smem.hist[0][digit],digit==first?__popcll(votes):1u);
''' if vote else '''      if (delta<=limit) atomicAdd(&smem.hist[0][digit],1u);
''')+'''    }
'''+x[d:e]+'''  uint32_t equal=0, above=0;
#pragma unroll
  for (int j=0;j<items;++j) {
    equal |= uint32_t(values[j]==cutoff) << j;
    above |= uint32_t(values[j]>cutoff) << j;
  }
  const auto rank=block_rank(__popc(equal)+(__popc(above)<<16),smem.sums);
  const uint32_t before=rank.before&65535u;
  uint32_t pos=(rank.before>>16)+min(before,ties_left);
  if (before>=ties_left) equal=0;
  else if (before+__popc(equal)>ties_left) {
    auto discard=equal;
    for (auto i=before;i<ties_left;++i) discard&=discard-1;
    equal^=discard;
  }
  auto bits=equal|above;
  while (bits) {
    const auto i=start+__ffs(bits)-1-rem;
    out[pos++]=offset+static_cast<int32_t>(physical(i));
    bits&=bits-1;
  }
}

'''
    return x[:a]+prefix+load+body+x[a:f]+'''  const auto rem= reinterpret_cast<uintptr_t>(in)/sizeof(float) & 3u;
  if (narrow && skip && length-skip+rem<=12*TopKConfig::kBlockSize)
    repair_local(in,out,length,offset,smem);
  else '''+x[f:].lstrip()

current('ad0','u3 contiguous register groups in normal repair',contiguous(u3))
current('ad1','ad0 wave votes',contiguous(u3,True))
current('ad2','ad0 roll digit pass',contiguous(u3,False,False))
current('ad3','ad0 scalar loads',contiguous(u3,False,True,False))

def local_digit(x,adaptive=False,reduce=True,second=False):
    a=x.index('    for (uint32_t i = head + 4 * tx;',x.index('SGL_DEVICE void repair_impl'))
    b=x.index('        // Merge the lane-zero digit',a)
    c=x.index('    __syncthreads();',b)
    hot='''    const auto sample = (radix_key(in[physical(length/2+1)])-threshold)>>shift;
    uint32_t hits=0;
'''
    body=x[a:b]+'''        if (delta <= limit) {
          if (digit == sample) ++hits;
          else atomicAdd(&smem.hist[shard][digit],1u);
        }
      }
    }
'''+('''    hits=warp::reduce_sum(hits);
    if (tx%kWarpSize==0 && hits) atomicAdd(&smem.hist[shard][sample],hits);
''' if reduce else '''    if (hits) atomicAdd(&smem.hist[shard][sample],hits);
''')
    if adaptive:
        plain=x[a:b]+'''        if (delta <= limit) atomicAdd(&smem.hist[shard][digit],1u);
      }
    }
'''
        body='''    const auto probe=(radix_key(in[physical(tx%64)])-threshold)>>shift;
    if (__popcll(__ballot(sample==probe)) >= 24) {
'''+body+'''    } else {
'''+plain+'''    }
'''
    if second:
        hot=hot.replace('length/2+1','length/2')
    return x[:a]+hot+body+x[c:]

current('ae0','u3 per-wave dominant radix digit',local_digit(u3))
current('ae1','ae0 skip reduction on diffuse digits',local_digit(u3,True))
current('ae2','ae0 per-thread dominant digit',local_digit(u3,False,False))
current('ae3','ae0 central probe',local_digit(u3,False,True,True))

def register_tail(x):
    a=x.index('    // A vector `vi`',x.index('struct TopKRegister'))
    b=x.index('    const uint32_t num_full',a)
    c=x.index('    if (tx >= kBlockSize - tail)',b)
    d=x.index('    const auto total =',c)
    q=x.index('    // Phase 4: Handle ties.',d)
    y=x[b:c]+x[d:q]
    y=y.replace('      if (vi >= num_full) break;\n      local_vecs[i].load(problem.in, vi);','''      if (vi < num_full) local_vecs[i].load(problem.in,vi);
      else {
        local_vecs[i].fill(0.f);
        if (vi == num_full) {
#pragma unroll
          for (uint32_t j=0;j<kVecSize;++j)
            if (j<tail) local_vecs[i][j]=problem.in[tail_start+j];
        }
      }''')
    y=y.replace('if (vi >= num_full) break;', 'if (vi*kVecSize >= problem.seq_len) break;')
    y=y.replace('if (idx < left_skip) return;', 'if (idx < left_skip || idx >= problem.seq_len) return;')
    if 'if (tx >= kBlockSize - tail)' in y:
        y=y[:y.index('    if (tx >= kBlockSize - tail)')]+y[y.index('    if (take_all) return;'):]
    y=y.replace('vi < num_full ? saved[i][j] : extract_coarse_bin<kHistBits,true>(val)','saved[i][j]').replace('vi < num_full ? local_vecs[i][j] : problem.in[idx]','local_vecs[i][j]')
    return x[:a]+'''    // Assign the last partial vector to a single owner. Exclude its padding.
'''+y+x[q:]

def tail_key(x):
    a=x.index('    if (tx >= kBlockSize - tail)',x.index('struct TopKRegister'))
    b=x.index('    const auto total =',a)
    c=x.index('    if (tx >= kBlockSize - tail)',b)
    d=x.index('    if (take_all) return;',c)
    return x[:a]+'''    const auto idx_tail = tail_start + tx - (kBlockSize - tail);
    float value_tail=0.f;
    uint32_t bin_tail=0;
    if (tx>=kBlockSize-tail) {
      value_tail=problem.in[idx_tail];
      bin_tail=extract_coarse_bin<kHistBits,true>(value_tail);
      count_bin(bin_tail,idx_tail);
    }
'''+x[b:c]+'''    if (tx>=kBlockSize-tail) collect(value_tail,idx_tail,bin_tail);
'''+x[d:]

current('af0','u3 cache the scalar tail in its original lanes',tail_key(u3))
current('af1','u3 assign the full tail to its vector owner',register_tail(u3))
current('af2','ab1 single vector tail owner',register_tail(bytemask(u0)))

def certified(x,edge=False,reduce=True):
    a=x.index('    if (min(n1,n2) >= 8) {')
    b=x.index('        if (bin == hot)',a)
    c=x.index('      if (!track || !equal || sparse_winners)',b)
    d=x.index('  if (skip && length - skip <')
    before='''    const auto upper_bin = max(hot,other);
    const auto target = __shfl(value,primary == upper_bin ? 8 : second_lane,64);
    uint32_t first_upper=problem.seq_len, end_upper=left_skip;
'''
    inspect='''        if (__float_as_uint(val) != __float_as_uint(target)) {
          first_upper=min(first_upper,idx);
          end_upper=max(end_upper,idx+1);
        }
''' if edge else '''        if (bin==upper_bin) {
          first_upper=min(first_upper,idx);
          end_upper=max(end_upper,__float_as_uint(val)==__float_as_uint(target) ? idx+1 : 0xffffffffu);
        }
'''
    verify='''      // find_threshold already proved that the marked bucket exceeds K.
      // Check every item before emitting an arithmetic progression in repair.
      if (min(n1,n2)>=8 && smem->threshold_bin==upper_bin && smem->count_above==0) {
        const uint32_t population=smem->bucket_size;
        auto* limits=smem->histogram;
        if (tx==0) { limits[0]=problem.seq_len; limits[1]=left_skip; }
        __syncthreads();
''' + ('''#pragma unroll
        for (int d=32;d;d>>=1) {
          first_upper=min(first_upper,__shfl_xor(first_upper,d,64));
          end_upper=max(end_upper,__shfl_xor(end_upper,d,64));
        }
        if (tx%64==0) {
''' if reduce else '''        {
''')+'''          atomicMin(limits,first_upper);
          atomicMax(limits+1,end_upper);
        }
        __syncthreads();
        if (tx==0) {
'''+('''          const bool prefix=limits[0]-left_skip==population;
          const bool suffix=problem.seq_len-limits[1]==population;
          const bool proven=prefix || suffix;
          const auto begin=prefix ? 0u : limits[1]-left_skip;
''' if edge else '''          const bool proven=limits[1]<=problem.seq_len && limits[1]-limits[0]==population;
          const auto begin=limits[0]-left_skip;
''')+'''          problem.out[2]=proven ? begin : 0;
          problem.out[3]=proven ? 0xffffffffu : 0;
        }
        return;
      }
'''
    output='''  // Marker is outside the range of valid int32 sequence lengths.
  if (skip==0xffffffffu) {
    const uint32_t begin=out[2];
    const uint32_t i=threadIdx.x;
    __syncthreads();
    out[i]=offset+static_cast<int32_t>(begin+i);
    out[i+TopKConfig::kBlockSize]=offset+static_cast<int32_t>(begin+i+TopKConfig::kBlockSize);
    return;
  }
'''
    return x[:d]+output+x[d:a]+before+x[a:b]+inspect+x[b:c]+verify+x[c:]

current('ag0','u3 certify a single maximum plateau by bounds and exact bits',certified(u3))
current('ag1','ag0 require an exact maximum prefix or suffix',certified(u3,True))
current('ag2','ag0 per-thread bound updates',certified(u3,False,False))

def toggle(x,mode=0):
    a=x.index('  // A normal bucket spans')
    b=x.index('    for (uint32_t i = head + 4 * tx;',a)
    c=x.index('    __syncthreads();',b)
    r=x.index('        // Merge the lane-zero digit',b)
    t=x[b:r]+'''        if (delta<=limit) atomicAdd(&smem.hist[shard][digit],1u);
      }
    }
'''
    cond=['''  const bool simple=narrow && !skip && length>=32768 &&
      __float_as_uint(in[length/2])!=__float_as_uint(in[length/2+1]);
''','''  const auto p=length/2;
  const bool simple=narrow && !skip && length>=32768 &&
      __popcll(__ballot(__float_as_uint(in[p])==__float_as_uint(in[p+tx%64]))) < 8;
''','''  const bool simple=narrow && !skip && length>=32768 &&
      __float_as_uint(in[length/2])!=__float_as_uint(in[length/2+1]) &&
      __float_as_uint(in[length/4])!=__float_as_uint(in[length/4+1]);
'''][mode]
    return x[:a]+cond+x[a:b]+'''    if (simple) {
'''+''.join('  '+line for line in t.splitlines(True))+'''    } else {
'''+''.join('  '+line for line in x[b:c].splitlines(True))+'''    }
'''+x[c:]

current('ah0','u3 adjacent control for simple atomics',toggle(u3))
current('ah1','u3 sample 64 values for contention control',toggle(u3,1))
current('ah2','u3 check two adjacent pairs',toggle(u3,2))

def nested(x,after=False):
    # A nonempty row cannot have a compressed length of zero; reserve this
    # case for a fully certified sequence and keep the usual radix entry.
    a=x.index('  // Marker is outside')
    b=x.index('  if (skip && length - skip',a)
    body=x[x.index('  if (skip==',a):b].replace('skip==0xffffffffu','skip==length')
    x=x[:a]+x[b:]
    x=x.replace('problem.out[3]=proven ? 0xffffffffu : 0;', 'problem.out[3]=proven ? problem.seq_len-left_skip : 0;')
    if after:
        pos=x.index('  const auto cutoff = extract_exact_bin<true>(in[split-1]);')
        body=body.replace('skip==length','!length').replace('begin=out[2]','begin=split')
    else:
        pos=x.index('    repair_small(in, out')
        body=''.join('  '+l for l in body.splitlines(True))
    return x[:pos]+body+x[pos:]

def first_k(x):
    a=x.index('    uint32_t first_upper=')
    b=x.index('    } else if (track) {',a)
    c=x.index('          if (bin == hot)',b)
    d=x.index('      // The coarse histogram is dead.',c)
    return x[:a]+'''    bool exclude=false;
'''+x[a:c]+'''          // A different value in the same coarse bin can outrank the
          // sample. A hole in the initial K also prevents a direct write.
          exclude |= bin==hot || idx-left_skip<problem.topk;
'''+x[c:d]+'''      if (smem->threshold_bin==hot && smem->count_above==0 && !__syncthreads_or(exclude)) {
        if (tx==0) {
          problem.out[2]=0;
          problem.out[3]=problem.seq_len-left_skip;
        }
        return;
      }
'''+x[d:]

ag1=certified(u3,True)
current('aj0','ag1 encode zero residual length in short path',nested(ag1))
current('aj1','ag1 specialize zero residual inside small repair',nested(ag1,True))
current('aj2','aj0 also certify the initial K maximal items',first_k(nested(ag1)))
current('aj3','ag0 zero residual plus initial K proof',first_k(nested(certified(u3))))

aj2=first_k(nested(ag1))
def pairfast(x,one=False):
    a=x.index('      uint32_t hits2 = 0;',x.index('    bool exclude=false;'))
    b=x.index('    } else if (track && !equal',a)
    y='''      uint32_t hits2 = 0;
      const auto lower_bin = min(hot,other);
      const auto lower = __shfl(value,primary==lower_bin ? 8 : second_lane,64);
      for_each_input(problem.in, problem.seq_len, [&](float val, uint32_t idx) {
        if (idx < left_skip) return;
        if (__float_as_uint(val)==__float_as_uint(target)) ++hits;
        else {
          first_upper=min(first_upper,idx);
          end_upper=max(end_upper,idx+1);
          if (__float_as_uint(val)==__float_as_uint(lower)) ++hits2;
          else {
            const auto bin=extract_coarse_bin<kHistBits,true>(val);
            if (bin==upper_bin) ++hits;
            else if (bin==lower_bin) ++hits2;
            else atomicAdd(&smem->histogram[bin],1u);
          }
        }
      });
      if (hits) atomicAdd(&smem->histogram[upper_bin],hits);
      if (hits2) atomicAdd(&smem->histogram[lower_bin],hits2);
'''
    if one:
        y=y.replace('          first_upper=min(first_upper,idx);','')
    return x[:a]+y+x[b:]

def no_extra_barrier(x):
    a=x.index('      if (smem->threshold_bin==hot && smem->count_above==0')
    b=x.index('      // The coarse histogram is dead.',a)
    y=x[:a]+x[b:]
    y=y.replace('      auto* bounds = smem->histogram;','      auto* bounds = smem->histogram;').replace(
        'if (tx == 0) { bounds[0] = left_skip; bounds[1] = problem.seq_len; }',
        'if (tx == 0) { bounds[0] = left_skip; bounds[1] = problem.seq_len; bounds[2]=0; }')
    y=y.replace('      if (tx % 64 == 0) {\n        atomicMax(bounds, lo);','''      const auto excluded=__ballot(exclude);
      if (tx % 64 == 0) {
        if (excluded) atomicOr(bounds+2,1u);
        atomicMax(bounds, lo);''')
    y=y.replace('        const uint32_t first = (bounds[0]', '''        if (!bounds[2] && smem->threshold_bin==hot && smem->count_above==0) {
          problem.out[2]=0;
          problem.out[3]=problem.seq_len-left_skip;
          return;
        }
        const uint32_t first = (bounds[0]''')
    assert 'excluded=__ballot' in y
    return y

current('ak0','aj2 bypass both exact sample conversions',pairfast(aj2))
current('ak1','aj2 reuse run-bound barriers for prefix verification',no_extra_barrier(aj2))
current('ak2','ak0 reuse run-bound barriers for prefix verification',no_extra_barrier(pairfast(aj2)))

ak0=pairfast(aj2)
ak2=no_extra_barrier(ak0)
def overlap(x,n):
    tag='#pragma unroll 1\n    for (uint32_t i = tx; i < size; i += threads)'
    assert x.count(tag)==1
    return x.replace(tag,tag.replace('unroll 1',f'unroll {n}'))

current('al0','ak2 final ballot scan unroll 2',overlap(ak2,2))
current('al1','ak2 final ballot scan unroll 4',overlap(ak2,4))
current('al2','ak2 final ballot scan unroll 8',overlap(ak2,8))
current('al3','u3 final ballot scan unroll 4',overlap(u3,4))

def upper_window(x,n,vector=True):
    a=x.index('  // A normal bucket spans')
    b=x.index('  // Only normal finite thresholds',a)
    hot='''  bool resolved=false;
  // Only attempt this on long, uncompressed rows in normal finite bins.
  // The hint already excludes every higher bin from ties_left.
  if (narrow && !skip && length>=32768 && limit+1>=WINDOW) {
    constexpr uint32_t items=WINDOW/threads;
    const uint32_t upper=threshold+limit;
#pragma unroll
    for (uint32_t j=0; j<items; ++j) smem.edge[tx+j*threads]=0;
    __syncthreads();
    const auto tally=[&](float val) {
      const auto delta=upper-radix_key(val);
      if (delta<WINDOW) atomicAdd(&smem.edge[delta],1u);
    };
LOAD
    __syncthreads();
    uint32_t bins_here[items],total=0;
#pragma unroll
    for (uint32_t j=0; j<items; ++j) {
      bins_here[j]=smem.edge[tx*items+j];
      total+=bins_here[j];
    }
    const auto partial=block_rank(total,smem.sums);
    resolved=partial.total>=ties_left;
    if (resolved) {
      auto before=partial.before;
#pragma unroll
      for (uint32_t j=0;j<items;++j) {
        if (before<ties_left && before+bins_here[j]>=ties_left) {
          smem.digit=upper-(tx*items+j);
          smem.remaining=ties_left-before;
        }
        before+=bins_here[j];
      }
      __syncthreads();
      threshold=smem.digit;
      ties_left=smem.remaining;
    }
  }
  // A shortfall is not evidence of a particular cutoff. Re-run both
  // radix digits over the entire original interval with its original rank.
  if (!resolved) {
'''.replace('WINDOW',str(n)+'u').replace('LOAD','''    if (tx < head) tally(in[tx]);
    if (tx < length-tail) tally(in[tail+tx]);
    for (uint32_t i=head+4*tx;i<tail;i+=4*threads) {
      AlignedVector<float,4> v;
      v.load(in+i);
#pragma unroll
      for (uint32_t j=0;j<4;++j) tally(v[j]);
    }''' if vector else '''    for (uint32_t i=tx;i<length;i+=threads) tally(in[i]);''')
    x=x[:a]+hot+''.join('  '+l for l in x[a:b].splitlines(True))+'  }\n'+x[b:]
    return x.replace('  uint32_t hist[kShards][kBins];','  uint32_t hist[kShards][kBins];\n  uint32_t edge['+str(n)+'];')

current('am0','ak2 highest 2048 key interval with checked rank',upper_window(ak2,2048))
current('am1','ak2 highest 3072 key interval with checked rank',upper_window(ak2,3072))
current('am2','ak2 highest 1024 key interval with checked rank',upper_window(ak2,1024))
current('am3','am0 scalar loads',upper_window(ak2,2048,False))

def vector_final(x,only_long=True):
    a=x.index('  // Store both masks in input order')
    b=x.index('    static_assert(span < 65536);',a)
    c=x.index('  }\n}',b)
    # Avoid invalid reads of both the row prefix and the scalar end.
    body='''  constexpr uint32_t span=threads*32;
  constexpr uint32_t words=1;
  const uint32_t rem=(reinterpret_cast<uintptr_t>(in)/sizeof(float))&3u;
  const auto extent=length+rem;
  uint32_t base=0;
  for (uint32_t start=0;start<extent && base<k;start+=span) {
    // Store one byte for each aligned float4. Low nibble denotes ties,
    // high nibble denotes strictly greater scores.
    auto bytes=reinterpret_cast<unsigned char*>(smem.packed);
    const uint32_t size=min(span,extent-start);
    for (uint32_t it=tx;it<threads*8;it+=threads) {
      const uint32_t i=start+it*4;
      uint32_t mask=0;
      if (i>=rem && i+4<=extent) {
        AlignedVector<float,4> v;
        v.load(in+physical(i-rem));
#pragma unroll
        for (uint32_t j=0;j<4;++j) {
          const auto key=extract_exact_bin<true>(v[j]);
          const bool eq=narrow ? v[j]==cutoff : key==threshold;
          const bool gt=narrow ? v[j]>cutoff : key>threshold;
          mask |= (uint32_t(eq) | (uint32_t(gt)<<4)) << j;
        }
      } else if (i<extent) {
#pragma unroll
        for (uint32_t j=0;j<4;++j) {
          const auto index=i+j-rem;
          if (index>=length) continue;
          const auto v=in[physical(index)];
          const auto key=extract_exact_bin<true>(v);
          const bool eq=narrow ? v==cutoff : key==threshold;
          const bool gt=narrow ? v>cutoff : key>threshold;
          mask |= (uint32_t(eq) | (uint32_t(gt)<<4)) << j;
        }
      }
      bytes[it]=static_cast<unsigned char>(mask);
    }
    __syncthreads();
    const auto compact=[](uint32_t x) {
      x = (x & 0x000f000fu) | ((x>>4)&0x00f000f0u);
      return (x&255u) | ((x>>8)&0xff00u);
    };
    auto a=smem.packed[2*tx],b=smem.packed[2*tx+1];
    uint32_t tied[1]={compact(a) | (compact(b)<<16)};
    uint32_t result[1]={compact(a>>4) | (compact(b>>4)<<16)};
    const auto count=__popc(tied[0])+(__popc(result[0])<<16);
'''+x[b:c].replace('out, offset, start, base + rank.before, split, skip','out, offset-static_cast<int32_t>(rem), start, base + rank.before, split+rem, skip')+'''  }
'''
    if only_long:
        body='''  if (narrow && !skip && length>=32768) {
'''+''.join('  '+line for line in body.splitlines(True))+'''    return;
  }
'''
        x=x[:a]+body+x[a:]
        x=x.replace('  uint32_t bits[1 * TopKConfig::kBlockSize];','  uint32_t packed[2048];\n  uint32_t bits[1 * TopKConfig::kBlockSize];')
    else:
        x=x[:a]+body+x[c+4:]
        x=x.replace('  uint32_t bits[1 * TopKConfig::kBlockSize];\n  uint32_t greater[1 * TopKConfig::kBlockSize];','  uint32_t packed[2048];')
    return x

current('an0','ak2 vector final pass on long normal rows',vector_final(ak2))
current('an1','ak2 vector final pass on all regular repairs',vector_final(ak2,False))
current('an2','am0 vector final pass on all regular repairs',vector_final(upper_window(ak2,2048),False))
current('an3','u3 vector final pass on all regular repairs',vector_final(u3,False))

def fuse_edge(x,probe='dense',slots=2046):
    a=x.index('    if (min(n1,n2) >= 8) {')
    b=x.index('      // find_threshold already proved',a)
    condition={
        'dense':'!equal',
        'near':'__popcll(__ballot(upper-( __float_as_uint(problem.in[left_skip+tx%64])^sign_mask)<edge_size))>=1',
        'wide':'__popcll(__ballot(upper-(__float_as_uint(value)^sign_mask)<edge_size))>=2',
    }[probe]
    edge='''    // Reuse the temporary index array only when no first-bin stash
    // can be live. Entries 0 and 1 are reserved for the repair marker.
    constexpr uint32_t edge_size=SLOTS;
    const auto sign_mask=hot<0x800 ? ~0u : 0x80000000u;
    const auto upper=repair_boundary(hot+1)-1u;
    const bool regular=(hot>0x040 && hot<0x7c0)||(hot>0x840 && hot<0xfbf);
    const bool refine=regular && track && min(n1,n2)<8 && candidate==hot &&
                      problem.seq_len>=32768 && (COND);
    if (refine) {
      const auto low=repair_boundary(hot);
      problem.out[tx]=problem.out[tx+kBlockSize]=0;
      __syncthreads();
      for_each_input(problem.in,problem.seq_len,[&](float val,uint32_t idx) {
        if (idx<left_skip) return;
        const uint32_t delta=upper-(__float_as_uint(val)^sign_mask);
        if (delta<=upper-low) {
          ++hits;
          if (delta<edge_size) atomicAdd(problem.out+2+delta,1);
        } else atomicAdd(&smem->histogram[extract_coarse_bin<kHistBits,true>(val)],1u);
      });
      if (hits) atomicAdd(&smem->histogram[hot],hits);
    } else '''.replace('COND',condition).replace('SLOTS',str(slots))
    use='''      if (refine) {
        if (tx==0) problem.out[2]=problem.out[3]=0;
        // The first two edge counters are still needed. Delay metadata
        // publication until after block_rank's barriers.
        if (smem->threshold_bin==hot) {
          const auto i=tx*2;
          const uint32_t first=i<edge_size ? problem.out[2+i] : 0;
          const uint32_t next=i+1<edge_size ? problem.out[3+i] : 0;
          const auto rank=block_rank(first+next,smem->warp_sum);
          const uint32_t q=problem.topk-smem->count_above;
          if (rank.total>=q) {
            if (rank.before<q && rank.before+first+next>=q) {
              const bool second=rank.before+first<q;
              problem.out[1]=static_cast<int32_t>(0x80000000u|(hot<<12)|(q-rank.before-(second?first:0)));
              problem.out[2]=static_cast<int32_t>(upper-i-uint32_t(second));
              problem.out[3]=0;
            }
            return;
          }
        }
        if (tx==0) problem.out[2]=problem.out[3]=0;
        return;
      }
'''.replace('        if (tx==0) problem.out[2]=problem.out[3]=0;\n        // The','        // The')
    x=x[:a]+edge+x[a:b].lstrip()+use+x[b:]
    x=x.replace('  const auto bin = hint >> 12;','  const auto bin = (hint >> 12)&4095u;').replace('  const uint32_t bin = uint32_t(out[1]) >> 12;','  const uint32_t bin = (uint32_t(out[1]) >> 12)&4095u;')
    a=x.index('  // A normal bucket spans')
    b=x.index('  // Only normal finite thresholds',a)
    return x[:a]+'''  if (narrow && (hint>>31)) {
    // Exact ordered key from the proven upper interval. skip is zero.
    threshold=split;
  } else {
'''+''.join('  '+l for l in x[a:b].splitlines(True))+'  }\n'+x[b:]

current('ao0','ak2 fuse exact upper interval into diffuse hot pass',fuse_edge(ak2))
current('ao1','ao0 probe upper interval on 64 consecutive scores',fuse_edge(ak2,'near'))
current('ao2','ao0 reuse initial probes to gate exact interval',fuse_edge(ak2,'wide'))

def exact_emit(x,probe='dense',blocked=True):
    fused=fuse_edge(x,probe)
    # Keep the normal repair unmodified. A residual length of one conveys
    # the exact normal threshold, a residual of zero the certified prefix.
    a=x.index('    repair_small(in, out')
    b=x.index('    if (min(n1,n2) >= 8) {')
    c=fused.index('    // Reuse the temporary index array')
    suffix=fused[c:].replace('problem.out[3]=0;\n            }\n            return;',
                                'problem.out[3]=problem.seq_len-left_skip-1;\n            }\n            return;')
    assert 'problem.out[3]=problem.seq_len-left_skip-1;' in suffix
    src=vector_final(x,False) if blocked else x
    p=src.index('  constexpr uint32_t span=threads*32;') if blocked else src.index('  // Store both masks in input order')
    body=src[p:src.index('\n}\n\n// The compacted row',p)]
    code='''    if (length-skip==1) {
      const uint32_t hint=out[1];
      const uint32_t threshold=out[2];
      const uint32_t bin=(hint>>12)&4095u;
      uint32_t ties_left=hint&4095u;
      const auto cutoff=__uint_as_float(threshold^(bin<0x800 ? ~0u : 0x80000000u));
      const auto tx=threadIdx.x;
      constexpr uint32_t threads=TopKConfig::kBlockSize;
      constexpr uint32_t k=TopKConfig::kMaxTopK;
      constexpr bool narrow=true;
      constexpr uint32_t split=0;
      const auto physical=[](uint32_t i){return i;};
      __syncthreads();
'''+''.join('    '+line for line in body.replace('split+rem, skip','split+rem, 0').replace('split, skip','split, 0').splitlines(True))+'''
      return;
    }
'''
    y=x[:a]+code+x[a:b]+suffix
    if blocked:
        y=y.replace('  uint32_t bits[1 * TopKConfig::kBlockSize];\n  uint32_t greater[1 * TopKConfig::kBlockSize];','  uint32_t packed[2048];')
        y=y.replace('smem.bits[','smem.packed[').replace('smem.greater[','smem.packed[1024+')
    return y

current('ap0','ao0 exact vector emit in short dispatch',exact_emit(ak2))
current('ap1','ao1 exact vector emit in short dispatch',exact_emit(ak2,'near'))
current('ap2','ao2 exact vector emit in short dispatch',exact_emit(ak2,'wide'))
current('ap3','ao1 exact ballot emit in short dispatch',exact_emit(ak2,'near',False))

def scalar_budget(x,n=80):
    return x.replace('#define TOPK_KERNEL __global__','#define TOPK_KERNEL __global__ __attribute__((amdgpu_num_sgpr('+str(n)+')))')

an2=vector_final(upper_window(ak2,2048),False)
ap0=exact_emit(ak2)
ap1=exact_emit(ak2,'near')
ap2=exact_emit(ak2,'wide')
current('aq0','ak2 SGPR budget control',scalar_budget(ak2))
current('aq1','an2 cap SGPR to 80',scalar_budget(an2))
current('aq2','ap0 cap SGPR to 80',scalar_budget(ap0))
current('aq3','ap1 cap SGPR to 80',scalar_budget(ap1))
current('aq4','ap2 cap SGPR to 80',scalar_budget(ap2))
current('aq5','am0 cap SGPR to 80',scalar_budget(upper_window(ak2,2048)))

current('ar0','ak2 request 84 scalar registers',scalar_budget(ak2,84))
current('ar1','an2 request 84 scalar registers',scalar_budget(an2,84))
current('ar2','ap0 request 84 scalar registers',scalar_budget(ap0,84))
current('ar3','ap1 request 84 scalar registers',scalar_budget(ap1,84))
current('ar4','ap2 request 84 scalar registers',scalar_budget(ap2,84))

def disperse(x,n,near=True):
    # Probe n 64-score stripes spread across the interior of the row.
    a=x.index('    const bool refine=regular')
    b=x.index('    if (refine) {',a)
    return x[:a]+'''    bool refine=false;
    if (regular && track && min(n1,n2)<8 && candidate==hot && problem.seq_len>=32768) {
      const auto lane=tx%64;
      bool found=false;
#pragma unroll
      for (uint32_t j=0;j<STRIPES;++j) {
        const auto pos=left_skip+(2*j+1)*((problem.seq_len-left_skip)/(2*STRIPES))+lane;
        const auto test=__float_as_uint(problem.in[pos]);
        found |= CONDITION;
      }
      refine=__ballot(found)!=0;
    }
'''.replace('STRIPES',str(n)).replace('CONDITION','upper-(test^sign_mask)<edge_size' if near else 'test!=__float_as_uint(sample) && upper-(test^sign_mask)<=upper-repair_boundary(hot)')+x[b:]

def prefetch2(x,reduced=False):
    # Match the partner's b02 look-ahead, optionally with b05 reduction.
    a=x.index('      for_each_input(',x.index('    } else if (track) {'))
    b=x.index('      });\n      if (hits)',a)
    c=x.index('    } else {',b)
    return x[:a]+x[a:b].replace('for_each_input(problem.in, problem.seq_len, [&](float val, uint32_t idx)', 'const auto visit = [&](float val, uint32_t idx)')+'''      };
      const uint32_t full=problem.seq_len/kVecSize;
      const uint32_t tail=full*kVecSize;
      vec_t next,ahead;
      if (tx<full) next.load(problem.in,tx);
      if (tx+kBlockSize<full) ahead.load(problem.in,tx+kBlockSize);
      for (uint32_t vi=tx;vi<full;vi+=kBlockSize) {
        const auto cur=next;
        if (vi+kBlockSize<full) next=ahead;
        if (vi+2*kBlockSize<full) ahead.load(problem.in,vi+2*kBlockSize);
#pragma unroll
        for (uint32_t j=0;j<kVecSize;++j) visit(cur[j],vi*kVecSize+j);
      }
      if (tx<problem.seq_len-tail) visit(problem.in[tail+tx],tail+tx);
'''+('''      const auto total=warp::reduce_sum(hits);
      if (tx%kWarpSize==0 && total) atomicAdd(&smem->histogram[hot],total);
''' if reduced else '''      if (hits) atomicAdd(&smem->histogram[hot],hits);
''')+x[c:]

ar3=scalar_budget(ap1,84)
as1=disperse(ar3,4)
current('as0','ar3 move 64 probes to the middle',disperse(ar3,1))
current('as1','ar3 sample four dispersed stripes',as1)
current('as2','ar3 look for hot-bin variation',disperse(ar3,1,False))
current('as3','as1 two-ahead loads for certified runs',prefetch2(as1))
current('as4','as3 reduce local counts per logical warp',prefetch2(as1,True))
current('as5','ak2 two-ahead loads and warp reduction control',prefetch2(ak2,True))

def admission(x,stripes,gate=False,margin=1):
    a=x.index('  if (narrow && !skip && length>=32768 && limit+1>=2048u)')
    b=x.index('    constexpr uint32_t items=2048u/threads;',a)
    # Identical sampling in every physical wave. A prediction never sets a rank.
    y='''  bool attempt=false;
  if (narrow && !skip && length>=32768 && limit+1>=2048u) {
    uint32_t near=0;
    uint32_t repeats=0;
#pragma unroll
    for (uint32_t s=0; s<STRIPES; ++s) {
      const auto base=(2*s+1)*(length/(2*STRIPES));
      const auto d=threshold+limit-radix_key(in[base+tx%64]);
      near+=__popcll(__ballot(d<2048));
GATE
    }
    attempt=uint64_t(near)*length>=MINIMUM*ties_leftCHECK;
  }
  if (attempt) {
'''.replace('STRIPES',str(stripes)).replace('MINIMUM',str(64*stripes//margin)+'u')
    y=y.replace('GATE','''      const auto center=__shfl(d,1,64);
      repeats+=__popcll(__ballot(d<2048 && d==center));''' if gate else '')
    y=y.replace('CHECK',' && repeats<'+str(20*stripes) if gate else '')
    return x[:a]+y+x[b:]

aq1=scalar_budget(an2)
current('at0','aq1 require observed upper coverage in 64 items',admission(aq1,1))
current('at1','aq1 require observed upper coverage in 256 items',admission(aq1,4))
current('at2','at1 reject repeated high key collisions',admission(aq1,4,True))
current('at3','at2 half sampled coverage threshold',admission(aq1,4,True,2))
current('at4','at3 prefetch and fold local counts',prefetch2(admission(aq1,4,True,2),True))

def protect(x):
    # The stronger prefix argument may shorten a plateau only when the
    # residual will use a full rank search. Preserve repair_small's invariant.
    a=x.index('    bool exclude=false;')
    b=x.index('          if (idx < mid) lo =',a)
    c=x.index('      const auto excluded=__ballot(exclude);',b)
    d=x.index('        const uint32_t first = (bounds[0]',c)
    e=x.index('        problem.out[2] = first - left_skip;',d)
    return x[:a]+'''    bool unsafe=false;
'''+x[a:b]+'''          if (idx-left_skip<problem.topk && !(val>=sample)) unsafe=true;
'''+x[b:c]+'''      const auto failed=__ballot(unsafe);
'''+x[c:d].replace('if (excluded) atomicOr(bounds+2,1u);','''const uint32_t flags=uint32_t(excluded!=0) | (uint32_t(failed!=0)<<1);
        if (flags) atomicOr(bounds+2,flags);''').replace('if (!bounds[2] &&','if (!(bounds[2]&1u) &&')+'''        // Every item after K inside this range is dominated by the
        // first K scores if the prefix lower bound was proven.
        const uint32_t fallback=(bounds[0]+problem.topk+3u)&~3u;
        const uint32_t last=bounds[1]&~3u;
        uint32_t first=(max(bounds[0],left_skip+problem.topk)+3u)&~3u;
        if ((bounds[2]&2u) || (last>first && problem.seq_len-left_skip-(last-first)<2*problem.topk))
          first=fallback;
'''+x[e:]

ar1=scalar_budget(an2,84)
at3=admission(aq1,4,True,2)
current('au0','ak2 certified prefix with small repair protection',protect(ak2))
current('au1','ar1 certified prefix with small repair protection',protect(ar1))
current('au2','at3 certified prefix with small repair protection',protect(at3))
current('au3','au2 two-vector look ahead',prefetch2(protect(at3)))
current('au4','au3 fold local hot counts',prefetch2(protect(at3),True))
current('au5','as4 certified prefix with small repair protection',protect(prefetch2(as1,True)))

def guarded_bound(x,early):
    # Guarded b28/b31 prefix proof from the independent selection experiments.
    a=x.index('          if (idx < mid) lo =')
    b=x.index('        const uint32_t first = (bounds[0]',a)
    c=x.index('        problem.out[2] = first - left_skip;',b)
    y=x[:a]+'''          // K immediately preceding items dominate the deleted run
          // if every lower or unordered mismatch is at least K positions back.
          if (idx<mid) lo=max(lo,idx+1+(val>=sample ? 0u : problem.topk));
'''+x[x.index('          else hi',a):b]+'''        uint32_t first=(max(bounds[0],left_skip+problem.topk)+3u)&~3u;
        const uint32_t last=bounds[1]&~3u;
        if (last>first && problem.seq_len-left_skip-(last-first)<2*problem.topk)
          first=(bounds[0]+problem.topk+3u)&~3u;
'''+x[c:]
    if not early: return y
    a=y.index('    } else if (track) {')
    b=y.index('    } else {\n      for_each_input',a)
    c=y.index('    if (find_threshold<kExactLowIdx>',b)
    d=y.index('    const bool complete = min(n1,n2)',c)
    extra='!refine && ' if 'const auto sign_mask=hot' in y else ''
    return y[:a]+y[a:b].replace('    } else if (track) {','''    } else if (track) {
      uint32_t higher=0;''').replace('          else stash(bin,idx);','          else { higher+=bin>hot; stash(bin,idx); }')+'''      if (higher) atomicAdd(&smem->count_gt,higher);
'''+y[b:c]+'''    // Only the single-hot, unrefined loop has measured this count.
    const bool direct=EXTRAtrack && equal && !sparse_winners &&
                      smem->histogram[hot]>kMaxNumTie && smem->count_gt<problem.topk;
    if (direct && tx==0) {
      smem->threshold_bin=hot;
      smem->count_above=smem->count_gt;
      problem.out[0]=-2;
      problem.out[1]=(hot<<12)|(problem.topk-smem->count_gt);
    }
'''.replace('EXTRA',extra)+y[c:d].replace('if (find_threshold<','if (direct || find_threshold<').replace('auto* bounds = smem->histogram;', 'auto* bounds = smem->warp_sum;')+'''    if (tx==0) smem->count_gt=0;
'''+y[d:]

at4=prefetch2(at3,True)
as4=prefetch2(as1,True)
current('av0','at4 folded guarded prefix',guarded_bound(at4,False))
current('av1','av0 early hot rank',guarded_bound(at4,True))
current('av2','as4 folded guarded prefix',guarded_bound(as4,False))
current('av3','av2 early hot rank outside refinement',guarded_bound(as4,True))
current('av4','av1 without the hot warp reduction',guarded_bound(prefetch2(at3),True))
current('av5','av3 without the hot warp reduction',guarded_bound(prefetch2(as1),True))

def skip_floor(x,n):
    # A few deleted positions cannot amortize losing the uncompressed fast path.
    tag='        problem.out[3] = last > first ? last - first : 0;'
    assert x.count(tag)==1
    return x.replace(tag,'''        const auto removed=last>first ? last-first : 0u;
        problem.out[3]=removed>=FLOOR ? removed : 0u;'''.replace('FLOOR',str(n)+'u'))

av1=guarded_bound(at4,True)
av3=guarded_bound(as4,True)
current('aw0','av1 reject fragments shorter than 128',skip_floor(av1,128))
current('aw1','av1 reject fragments shorter than one K',skip_floor(av1,2048))
current('aw2','au4 reject fragments shorter than one K',skip_floor(protect(at4),2048))
current('aw3','av3 reject fragments shorter than one K',skip_floor(av3,2048))

def vector_fallback(x):
    # The short repair and exact-edge emitter share the same 8 KiB buffer.
    v=vector_final(ak2,False)
    return (x[:x.index('  // Store both masks in input order')]+
            v[v.index('  constexpr uint32_t span=threads*32;'):v.index('// The compacted row')]+
            x[x.index('// The compacted row'):])

def reject_hot(x,scaled=True):
    # Admission only affects work. All ranks come from full counts.
    assert x.count('      bool found=false;')==1
    return x.replace('      bool found=false;', '      uint32_t near=0,repeats=0;').replace(
        '        found |= upper-(test^sign_mask)<edge_size;', '''        const auto delta=upper-(test^sign_mask);
        near+=__popcll(__ballot(delta<edge_size));
        const auto ref=__shfl(delta,1,64);
        repeats+=__popcll(__ballot(delta<edge_size && delta==ref));''').replace(
        '      refine=__ballot(found)!=0;', '      refine=repeats<80 && '+(
            'uint64_t(near)*problem.seq_len>=128u*problem.topk;' if scaled else 'near!=0;'))

current('ax0','av3 vector fallback',vector_fallback(av3))
current('ax1','av3 reject repeated and sparse edge probes',reject_hot(av3))
current('ax2','ax1 vector fallback',vector_fallback(reject_hot(av3)))
current('ax3','ax2 keep single hits in the probe',vector_fallback(reject_hot(av3,False)))

aw1=skip_floor(av1,2048)
def compressed_window(x,probe=True):
    a=x.index('  // Only attempt this on long, uncompressed')
    b=x.index('  // A shortfall',a)
    y=x[a:b].replace('  // Only attempt this on long, uncompressed rows in normal finite bins.',
                     '  // A deleted, vector-aligned interval does not change the rank.')
    y=y.replace('!skip && length>=32768','(skip || length>=32768)')
    y=y.replace('in[base+tx%64]', 'in[physical(base+tx%64)]')
    y=y.replace('tally(in[tx]);','tally(in[physical(tx)]);').replace('tally(in[tail+tx]);','tally(in[physical(tail+tx)]);')
    y=y.replace('v.load(in+i);','v.load(in+physical(i));')
    if not probe: y=y.replace('    attempt=uint64_t(near)*length>=128u*ties_left && repeats<80;',
                              '    attempt=skip || (uint64_t(near)*length>=128u*ties_left && repeats<80);')
    return x[:a]+y+x[b:]

def tile_cache(x,probe=False,stripes=3):
    # Keep aligned vectors in registers from the histogram to final cutoff.
    # Cast neither the head nor the tail to a full vector outside the row.
    a=x.index('  };\n',x.index('  const auto radix_key = '))+5
    body='''  constexpr uint32_t stripes=STRIPES;
  const uint32_t pad=(4u-head)&3u;
  if (narrow && skip && length+pad<=stripes*4*threads && limit>=2047u) {
    const uint32_t upper=threshold+limit;
    PROBE
    AlignedVector<float,4> cache[stripes];
    smem.packed[tx]=smem.packed[tx+threads]=0;
    __syncthreads();
#pragma unroll
    for (uint32_t s=0;s<stripes;++s) {
      const uint32_t i=(s*threads+tx)*4;
      if (i>=pad && i+4<=length+pad) cache[s].load(in+physical(i-pad));
      else {
#pragma unroll
        for (uint32_t j=0;j<4;++j) {
          const uint32_t ix=i+j-pad;
          cache[s][j]=ix<length ? in[physical(ix)] : -__uint_as_float(0x7f800000u);
        }
      }
#pragma unroll
      for (uint32_t j=0;j<4;++j) {
        const uint32_t d=upper-radix_key(cache[s][j]);
        if (d<2048) atomicAdd(smem.packed+d,1u);
      }
    }
    __syncthreads();
    const auto first=smem.packed[2*tx],second=smem.packed[2*tx+1];
    const auto rank=block_rank(first+second,smem.sums);
    if (rank.total>=ties_left) {
      if (rank.before<ties_left && rank.before+first+second>=ties_left) {
        const bool next=rank.before+first<ties_left;
        smem.digit=upper-(2*tx+uint32_t(next));
        smem.remaining=ties_left-rank.before-(next ? first : 0u);
      }
      __syncthreads();
      const float cut=__uint_as_float(smem.digit^mask);
      const uint32_t quota=smem.remaining;
      auto* bytes=reinterpret_cast<unsigned char*>(smem.packed);
#pragma unroll
      for (uint32_t s=0;s<4;++s) {
        uint32_t v=0;
        if (s<stripes) {
#pragma unroll
          for (uint32_t j=0;j<4;++j) {
            const auto f=cache[s][j];
            v|=(uint32_t(f==cut) | (uint32_t(f>cut)<<4))<<j;
          }
        }
        bytes[tx+s*threads]=static_cast<unsigned char>(v);
      }
      __syncthreads();
      const auto compact=[](uint32_t v) {
        v=(v&0x000f000fu) | ((v>>4)&0x00f000f0u);
        return (v&255u) | ((v>>8)&0xff00u);
      };
      const auto z=smem.packed[tx];
      auto eq=compact(z);
      const auto gt=compact(z>>4);
      const auto both=block_rank(__popc(eq)+(__popc(gt)<<16),smem.sums);
      const uint32_t before=both.before&65535u;
      uint32_t pos=(both.before>>16)+min(before,quota);
      if (before>=quota) eq=0;
      else if (before+__popc(eq)>quota) {
        auto rest=eq;
        for (uint32_t j=before;j<quota;++j) rest&=rest-1;
        eq^=rest;
      }
      auto word=eq|gt;
      while (word) {
        const uint32_t i=16*tx+__ffs(word)-1-pad;
        out[pos++]=offset+static_cast<int32_t>(physical(i));
        word&=word-1;
      }
      return;
    }
    ENDPROBE
  }
'''.replace('STRIPES',str(stripes))
    predicate='''uint32_t coverage=0;
#pragma unroll
    for (uint32_t j=0;j<4;++j) {
      const auto i=(j*2+1)*(length/8)+tx%64;
      coverage+=__popcll(__ballot(upper-radix_key(in[physical(i)])<2048));
    }
    if (coverage*length>=128u*ties_left) {'''
    body=body.replace('ENDPROBE','}' if probe else '').replace('PROBE',predicate if probe else '')
    return x[:a]+body+x[a:]

current('ay0','aw1 probe the compacted interval',compressed_window(aw1))
current('ay1','aw1 always try upper window after compression',compressed_window(aw1,False))
current('ay2','aw1 compacted vectors retained across cutoff',tile_cache(aw1))
current('ay3','ay2 require estimated coverage',tile_cache(aw1,True))
current('ay4','av3 compacted vectors retained across cutoff',tile_cache(av3))

ax2=vector_fallback(reject_hot(av3))
def vector_probe(x):
    # Every wave samples the same contiguous 256 valid positions. The full
    # edge histogram, never the sample, decides if the hint is sufficient.
    a=x.index('      const auto lane=tx%64;\n      uint32_t near=0,repeats=0;')
    b=x.index('        const auto delta=upper-(test^sign_mask);',a)
    return x[:a]+'''      vec_t probe;
      probe.load(problem.in,problem.seq_len/8+tx%64);
      uint32_t near=0,repeats=0;
#pragma unroll
      for (uint32_t j=0;j<4;++j) {
        const auto test=__float_as_uint(probe[j]);
'''+x[b:]

def refined_direct(x,fold=False):
    a=x.index('    if (refine) {\n      const auto low=')
    b=x.index('    } else if (min(n1,n2)',a)
    c=x.index('    // Only the single-hot, unrefined')
    d=x.index('        if (smem->threshold_bin==hot) {',c)
    e=x.index('      // find_threshold already proved',d)
    y=x[a:b].replace('      const auto low=', '      uint32_t higher=0;\n      const auto low=').replace(
        '        } else atomicAdd(&smem->histogram[extract_coarse_bin<kHistBits,true>(val)],1u);',
        '''        } else {
          const auto bin=extract_coarse_bin<kHistBits,true>(val);
          higher+=bin>hot;
          atomicAdd(&smem->histogram[bin],1u);
        }''')
    if fold:
        y=y.replace('      if (hits) atomicAdd(&smem->histogram[hot],hits);','''      const auto total=warp::reduce_sum(hits);
      if (tx%kWarpSize==0 && total) atomicAdd(&smem->histogram[hot],total);''')
    return x[:a]+y+'''      if (higher) atomicAdd(&smem->count_gt,higher);
'''+x[b:c]+x[c:d].replace('Only the single-hot, unrefined loop has measured this count.',
        'The two single-hot paths have exact counts above the hot bin.').replace(
        '!refine && track && equal && !sparse_winners &&','(refine || (track && equal && !sparse_winners)) &&').replace(
        '      smem->threshold_bin=hot;\n      smem->count_above=smem->count_gt;', '''      if (!refine) {
        smem->threshold_bin=hot;
        smem->count_above=smem->count_gt;
      }''')+x[d:e].replace('if (smem->threshold_bin==hot)', 'if (direct || smem->threshold_bin==hot)').replace(
        'problem.topk-smem->count_above;', 'problem.topk-(direct ? smem->count_gt : smem->count_above);')+x[e:]

current('az0','ax2 aligned single stripe probe',vector_probe(ax2))
current('az1','ax2 count higher bins when refining',refined_direct(ax2))
current('az2','az1 fold hot counts per logical warp',refined_direct(ax2,True))
current('az3','az2 aligned single stripe probe',vector_probe(refined_direct(ax2,True)))
current('az4','av3 count higher bins when refining and fold hot counts',refined_direct(av3,True))

ay2=tile_cache(aw1)
ay3=tile_cache(aw1,True)
def cache_order(x,adaptive):
    # Partition contiguous runs instead of transposing byte masks in LDS.
    a=x.index('    AlignedVector<float,4> cache[stripes];')
    b=x.index('      auto* bytes=reinterpret_cast<unsigned char*>(smem.packed);',a)
    c=x.index('      const auto both=block_rank(',b)
    if adaptive:
        begin='''    const uint32_t extra=max((length+pad+3)/4,2u*threads)-2u*threads;
    const uint32_t begin=8*tx+4*min(tx,extra);
'''
        index='const uint32_t i=(s==2 && tx>=extra) ? length+pad : begin+4*s;'
    else:
        begin='    const uint32_t begin=12*tx;\n'
        index='const uint32_t i=begin+4*s;'
    return x[:a]+begin+x[a:b].replace('const uint32_t i=(s*threads+tx)*4;',index)+'''      uint32_t eq=0,gt=0;
#pragma unroll
      for (uint32_t s=0;s<stripes;++s) {
#pragma unroll
        for (uint32_t j=0;j<4;++j) {
          eq|=uint32_t(cache[s][j]==cut)<<(4*s+j);
          gt|=uint32_t(cache[s][j]>cut)<<(4*s+j);
        }
      }
'''+x[c:].replace('const uint32_t i=16*tx+__ffs(word)-1-pad;','const uint32_t i=begin+__ffs(word)-1-pad;',1)

def issue_first(x):
    a=x.index('    AlignedVector<float,4> cache[stripes];')
    b=x.index('#pragma unroll\n      for (uint32_t j=0;j<4;++j) {\n        const uint32_t d=upper-radix_key(cache',a)
    return x[:b]+'''    }
#pragma unroll
    for (uint32_t s=0;s<stripes;++s) {
'''+x[b:]

def trim_lds(x):
    return x.replace('      for (uint32_t s=0;s<4;++s) {\n        uint32_t v=0;', '''      for (uint32_t s=0;s<stripes;++s) {
        uint32_t v=0;''').replace('      const auto z=smem.packed[tx];','      const auto z=tx<stripes*threads/4 ? smem.packed[tx] : 0u;')

current('ba0','ay3 remove dead fourth stripe',trim_lds(ay3))
current('ba1','ay3 each lane owns twelve consecutive positions',cache_order(ay3,False))
current('ba2','ay3 each lane owns eight or twelve consecutive positions',cache_order(ay3,True))
current('ba3','ay3 load all vectors ahead of atomics',issue_first(ay3))
current('ba4','ba2 load all vectors ahead of atomics',issue_first(cache_order(ay3,True)))

def cache_sample(x,vector,one_wave=True,check_repeats=False):
    a=x.index('    uint32_t coverage=0;')
    b=x.index('    AlignedVector<float,4> cache[stripes];',a)
    c=x.index('#pragma unroll',b)
    samples=x[a:x.index('    if (coverage*length',a)]
    if vector:
        samples='''    const auto lane=tx%64;
    const auto pivot=(2*(lane/16)+1)*(length/8);
    const auto i=((pivot+pad)&~3u)-pad+4*(lane%16);
    AlignedVector<float,4> probes;
    probes.load(in+physical(i));
    uint32_t coverage=0;
#pragma unroll
    for (uint32_t j=0;j<4;++j) {
      const auto distance=upper-radix_key(probes[j]);
      coverage+=__popcll(__ballot(distance<2048));
    }
'''
    if check_repeats:
        samples=samples.replace('uint32_t coverage=0;','uint32_t coverage=0,repeats=0;').replace(
            '      coverage+=__popcll(__ballot(distance<2048));','''      coverage+=__popcll(__ballot(distance<2048));
      const auto ref=__shfl(distance,1,64);
      repeats+=__popcll(__ballot(distance<2048 && distance==ref));''')
    if not one_wave:
        return x[:a]+samples+x[x.index('    if (coverage*length',a):]
    samples=''.join('  '+line for line in samples.splitlines(True))
    guard='repeats<80 && ' if check_repeats else ''
    return x[:a]+'''    // Reuse the histogram initialization barrier to share one wave's decision.
    if (tx<64) {
'''+samples+'''      if (!tx) smem.digit=CHECKcoverage*length>=128u*ties_left;
    }
    smem.packed[tx]=smem.packed[tx+threads]=0;
    __syncthreads();
    if (smem.digit) {
    AlignedVector<float,4> cache[stripes];
'''.replace('CHECK',guard)+x[c:]

current('bb0','ay3 share the coverage decision across waves',cache_sample(ay3,False))
current('bb1','ay3 aligned four-stripe vector probe',cache_sample(ay3,True,False))
current('bb2','bb1 share the decision across waves',cache_sample(ay3,True))
current('bb3','bb2 reject repeated values in the sampled edge',cache_sample(ay3,True,True,True))

bb2=cache_sample(ay3,True)
bb3=cache_sample(ay3,True,True,True)
def require_coverage(x,factor,spread=False):
    token='coverage*length>=128u*ties_left'
    assert x.count(token)==1
    y=x.replace(token,f'coverage*length>={factor}u*ties_left')
    if spread:
        # The shortest regular residual contains 4096 scores. Even in
        # that case the aligned final vector stays inside the logical row.
        y=y.replace('const auto pivot=(2*(lane/16)+1)*(length/8);',
                    'const auto pivot=((2*lane+1)*length)/128;').replace(
                    'const auto i=((pivot+pad)&~3u)-pad+4*(lane%16);',
                    'const auto i=((pivot+pad)&~3u)-pad;')
    return y

def long_residual(x):
    return compressed_window(x).replace('(skip || length>=32768)',
        '((skip && length+pad>stripes*4*threads) || (!skip && length>=32768))').replace(
        'attempt=uint64_t(near)*length>=128u*ties_left && repeats<80;',
        'attempt=uint64_t(near)*length>=(skip ? 256u : 128u)*ties_left && repeats<80;')

bc2=require_coverage(bb3,256,True)
current('bc0','bb2 require expected count to reach the rank',require_coverage(bb2,256))
current('bc1','bb3 require expected count to reach the rank',require_coverage(bb3,256))
current('bc2','bc1 disperse the 64 probe vectors',bc2)
current('bc3','bc2 require 12.5 percent estimated surplus',require_coverage(bb3,288,True))
current('bc4','bc2 try the unbuffered window on longer residuals',long_residual(bc2))

def whole_hot(x,mode):
    # A fully identical vector cannot alter either bound. A vector containing
    # padding must still run the scalar checks to exclude those positions.
    a=x.index('#pragma unroll\n        for (uint32_t j=0;j<kVecSize;++j) visit(cur[j],vi*kVecSize+j);')
    b=x.index('      }\n      if (tx<problem.seq_len-tail)',a)
    flag='''        const auto bits=__float_as_uint(sample);
        const auto changed=(__float_as_uint(cur[0])^bits) | (__float_as_uint(cur[1])^bits) |
                           (__float_as_uint(cur[2])^bits) | (__float_as_uint(cur[3])^bits);
        const bool same=vi*kVecSize>=left_skip && changed==0;
'''
    if mode=='pair':
        flag='''        const uint64_t pair=uint64_t(__float_as_uint(sample))*0x100000001ull;
        uint64_t halves[2];
        __builtin_memcpy(halves,&cur,sizeof(halves));
        const bool same=vi*kVecSize>=left_skip && halves[0]==pair && halves[1]==pair;
'''
    if mode=='compare':
        flag='''        bool same=vi*kVecSize>=left_skip;
#pragma unroll
        for (uint32_t j=0;j<kVecSize;++j) same &= __float_as_uint(cur[j])==__float_as_uint(sample);
'''
    pred='__all(same)' if mode=='uniform' else 'same'
    return x[:a]+flag+'''        if (PRED) hits+=kVecSize;
        else {
#pragma unroll
          for (uint32_t j=0;j<kVecSize;++j) visit(cur[j],vi*kVecSize+j);
        }
'''.replace('PRED',pred)+x[b:]

current('bd0','ay3 four-way bitwise hot vector check',whole_hot(ay3,'compare'))
current('bd1','ay3 four-way xor reduction for identical vectors',whole_hot(ay3,'xor'))
current('bd2','ay3 compare two packed pairs',whole_hot(ay3,'pair'))
current('bd3','bd1 require a uniform fast branch',whole_hot(ay3,'uniform'))

def gated_hot(x,mode):
    vec=whole_hot(x,'pair')
    begin='      for (uint32_t vi=tx;vi<full;vi+=kBlockSize) {'
    end='      if (tx<problem.seq_len-tail) visit(problem.in[tail+tx],tail+tx);'
    def loop(y):
        pos=y.rindex(begin,0,y.index(end))
        return ''.join('  '+line for line in y[pos:y.index(end)].splitlines(keepends=True))
    gate={'length':'problem.seq_len-left_skip>=262144',
          'sample':'__all(__float_as_uint(value)==__float_as_uint(sample))',
          'area':'__all(__float_as_uint(problem.in[mid+tx%64])==__float_as_uint(sample))',
          'both':'problem.seq_len-left_skip>=262144 && __all(__float_as_uint(problem.in[mid+tx%64])==__float_as_uint(sample))'}[mode]
    pos=x.rindex(begin,0,x.index(end))
    return x[:pos]+'''      // Only choose a loop here. Every vector must still certify all four scores.
      if ('''+gate+''') {
'''+loop(vec)+'''      } else {
'''+loop(x)+'''      }
'''+x[x.index(end):]

for i,mode in enumerate(('length','sample','area','both')):
    current('be'+str(i),'bd2 use the packed loop only when indicated by '+mode,gated_hot(ay3,mode))


def group_hot(x,n,pipelined):
    # Group adjacent stripes. The final partial stripe retains the full visitor.
    a=x.index('      vec_t next,ahead;',x.index('struct TopKStreaming'))
    b=x.index('      if (tx<problem.seq_len-tail) visit(',a)
    stage='''      vec_t buf[group];
      if (vi+(group-1)*kBlockSize<full) {
#pragma unroll
        for (unsigned s=0;s<group;++s) buf[s].load(problem.in,vi+s*kBlockSize);
      }
''' if pipelined else ''
    load='''        for (unsigned s=0;s<group;++s) cur[s]=buf[s];
        if (vi+(2*group-1)*kBlockSize<full) {
#pragma unroll
          for (unsigned s=0;s<group;++s) buf[s].load(problem.in,vi+(group+s)*kBlockSize);
        }''' if pipelined else '''        for (unsigned s=0;s<group;++s) cur[s].load(problem.in,vi+s*kBlockSize);'''
    return x[:a]+'''      constexpr uint32_t group=GROUP;
      uint32_t vi=tx;
      const uint64_t pair=uint64_t(__float_as_uint(sample))*0x100000001ull;
'''.replace('GROUP',str(n))+stage+'''      for (;vi+(group-1)*kBlockSize<full;vi+=group*kBlockSize) {
        vec_t cur[group];
#pragma unroll
'''+load+'''
        bool same=vi*kVecSize>=left_skip;
#pragma unroll
        for (unsigned s=0;s<group;++s) {
          uint64_t halves[2];
          __builtin_memcpy(halves,&cur[s],sizeof(halves));
          same &= halves[0]==pair && halves[1]==pair;
        }
        if (same) hits+=group*kVecSize;
        else {
#pragma unroll
          for (unsigned s=0;s<group;++s) {
#pragma unroll
            for (unsigned j=0;j<kVecSize;++j) visit(cur[s][j],(vi+s*kBlockSize)*kVecSize+j);
          }
        }
      }
      for (;vi<full;vi+=kBlockSize) {
        vec_t cur;
        cur.load(problem.in,vi);
#pragma unroll
        for (unsigned j=0;j<kVecSize;++j) visit(cur[j],vi*kVecSize+j);
      }
'''+x[b:]

for i,(n,pipeline) in enumerate([(2,False),(2,True),(3,False),(4,False)]):
    current('bf'+str(i),'bd2 verify '+str(n)+' stripes per branch'+(' with look-ahead' if pipeline else ''),group_hot(ay3,n,pipeline))


bf2=group_hot(ay3,3,False)
bf1=group_hot(ay3,2,True)
def choose_groups(x,policy):
    # For small grids or very long rows, keep multiple loads outstanding.
    def bounds(src):
        a=src.index('      const uint32_t tail=full*kVecSize;',src.index('struct TopKStreaming'))
        return src.index('\n',a)+1,src.index('      if (tx<problem.seq_len-tail) visit(',a)
    def loop(src):
        a,b=bounds(src)
        return ''.join(line if line.startswith('#') else '  '+line for line in src[a:b].splitlines(True))
    a,b=bounds(x)
    flag={'length':'problem.seq_len-left_skip>=262144',
          'grid':'single_round',
          'both':'single_round && problem.seq_len-left_skip>=262144'}[policy]
    combo=x[:a]+f'      if ({flag}) {{\n'+loop(whole_hot(ay3,'pair'))+'      } else {\n'+loop(x)+'      }\n'+x[b:]
    if policy!='length':
        a=combo.index('struct TopKStreaming')
        combo=combo[:a]+combo[a:].replace('uint32_t left_skip = 0) {','uint32_t left_skip = 0, bool single_round = false) {',1).replace(
            'Streaming::forward<kPDL, kExactLowIdx>(problem, &smem, rem);',
            'Streaming::forward<kPDL, kExactLowIdx>(problem, &smem, rem, gridDim.x<=2u*params.capacity);')
    return combo

current('bg0','bf2 prefetch the next three vectors',group_hot(ay3,3,True))
current('bg1','bf2 switch to bd2 for long rows',choose_groups(bf2,'length'))
current('bg2','bf2 switch to bd2 for a single round of blocks',choose_groups(bf2,'grid'))
current('bg3','bf2 switch for a single round of long rows',choose_groups(bf2,'both'))
current('bg4','bf1 switch to bd2 for long rows',choose_groups(bf1,'length'))


bg0=group_hot(ay3,3,True)
bg1=choose_groups(bf2,'length')
bg2=choose_groups(bf2,'grid')
def deeper_prefetch(x,depth):
    a=x.index('        vec_t next,ahead;',x.index('struct TopKStreaming'))
    b=x.index('          const uint64_t pair=',a)
    return x[:a]+'''        constexpr unsigned depth=DEPTH;
        vec_t pending[depth];
#pragma unroll
        for (unsigned s=0;s<depth;++s)
          if (tx+s*kBlockSize<full) pending[s].load(problem.in,tx+s*kBlockSize);
        for (uint32_t vi=tx;vi<full;vi+=kBlockSize) {
          const auto cur=pending[0];
#pragma unroll
          for (unsigned s=1;s<depth;++s)
            if (vi+s*kBlockSize<full) pending[s-1]=pending[s];
          if (vi+depth*kBlockSize<full) pending[depth-1].load(problem.in,vi+depth*kBlockSize);
'''.replace('DEPTH',str(depth))+x[b:]

bh0=choose_groups(bg0,'length')
bh1=choose_groups(bg0,'both')
current('bh0','bg0 use packed single-vector loop on long rows',bh0)
current('bh1','bg0 switch on a single round of long rows',bh1)
current('bh2','bh0 prefetch three independent vectors on long rows',deeper_prefetch(bh0,3))
current('bh3','bh0 prefetch four independent vectors on long rows',deeper_prefetch(bh0,4))
def above_cu(x):
    pos=x.index('struct TopKStreaming')
    return x[:pos]+x[pos:].replace('if (problem.seq_len-left_skip>=262144) {',
        'if (problem.seq_len-left_skip>=262144 && multi_block) {').replace(
        'uint32_t left_skip = 0) {','uint32_t left_skip = 0, bool multi_block = true) {',1).replace(
        'Streaming::forward<kPDL, kExactLowIdx>(problem, &smem, rem);',
        'Streaming::forward<kPDL, kExactLowIdx>(problem, &smem, rem, gridDim.x>params.capacity);')
current('bh4','bh0 keep grouping for at most one block per CU',above_cu(bh0))


def exact_anchor(x,fold=False):
    # A regular coarse bucket is monotone and contains neither NaNs nor signed zero.
    # Equal keys within it can therefore be counted with bitwise equality.
    x=x.replace('    uint32_t repair_hint;', '''    uint32_t repair_hint;
    uint32_t different, better;''')
    pos=x.index('struct TopKStreaming')
    y=x[pos:].replace('      smem->count_gt = 0;', '''      smem->count_gt = 0;
      smem->different = smem->better = 0;''',1)
    a=y.index('      uint32_t higher=0;')
    b=y.index('      if (higher) atomicAdd(&smem->count_gt,higher);',a)
    part=y[a:b].replace('uint32_t higher=0;','uint32_t higher=0,different=0,better=0;')
    part=part.replace('if (bin == hot) ++hits;', '''if (bin == hot) {
            ++hits;
            ++different;
            better+=val>sample;
          }''')
    if fold:
        part+='''      const auto changed=warp::reduce_sum(different);
      const auto above=warp::reduce_sum(better);
      if (tx%kWarpSize==0 && changed) {
        atomicAdd(&smem->different,changed);
        atomicAdd(&smem->better,above);
      }
'''
    else:
        part+='''      if (different) atomicAdd(&smem->different,different);
      if (better) atomicAdd(&smem->better,better);
'''
    y=y[:a]+part+y[b:]
    mark='        problem.out[3]=removed>=2048u ? removed : 0u;'
    assert y.count(mark)==1
    y=y.replace(mark,mark+'''
        // Reserve bit 31 only on uncompressed, regular, single-hot rows.
        const bool normal=(hot>0x040 && hot<0x7c0) || (hot>0x840 && hot<0xfbf);
        if (direct && normal && removed<2048u) {
          const auto above=smem->count_gt+smem->better;
          const auto copies=smem->histogram[hot]-smem->different;
          if (above<problem.topk && above+copies>=problem.topk) {
            problem.out[1]=static_cast<int32_t>(0x80000000u|(hot<<12)|(problem.topk-above));
            problem.out[2]=static_cast<int32_t>(extract_exact_bin<true>(sample));
          }
        }''')
    x=x[:pos]+y
    assert x.count('  bool resolved=false;')==1
    x=x.replace('  const auto bin = hint >> 12;', '  const auto bin = (hint >> 12)&4095u;')
    x=x.replace('  const uint32_t bin = uint32_t(out[1]) >> 12;', '  const uint32_t bin = (uint32_t(out[1]) >> 12)&4095u;')
    x=x.replace('  bool resolved=false;', '''  bool resolved=narrow && (hint>>31);
  if (resolved) threshold=split;  // skip is zero, so physical(i) is still i.''')
    return x.replace('if (narrow && !skip && length>=32768', 'if (!resolved && narrow && !skip && length>=32768')

current('bi0','bg1 certify the sample as the exact cutoff',exact_anchor(bg1))
current('bi1','bi0 fold exact counters per logical warp',exact_anchor(bg1,True))
current('bi2','bh0 certify the sample as the exact cutoff',exact_anchor(bh0))
current('bi3','bi2 fold exact counters per logical warp',exact_anchor(bh0,True))


def tile_rank(x,width=32,dpp=False,barrier=True):
    # The two cache-only rank calls never reuse sums until a later block barrier.
    a=x.index('  if (narrow && skip && length+pad')
    b=x.index('  bool resolved=false;',a)
    assert x[a:b].count('block_rank(')==2
    x=x[:a]+x[a:b].replace('block_rank(','cache_rank(')+x[b:]
    pos=x.index('template <uint32_t Words>',x.index('SGL_DEVICE BlockRank block_rank'))
    scan='''SGL_DEVICE uint32_t scan16(uint32_t v) {
  // Four shifts within one 16-lane row, with zero outside that row.
  v+=__builtin_amdgcn_mov_dpp(v,0x111,15,15,true);
  v+=__builtin_amdgcn_mov_dpp(v,0x112,15,15,true);
  v+=__builtin_amdgcn_mov_dpp(v,0x114,15,15,true);
  v+=__builtin_amdgcn_mov_dpp(v,0x118,15,15,true);
  return v;
}
SGL_DEVICE uint32_t scan32(uint32_t v) {
  const auto row=scan16(v);
  const auto carry=__shfl(row,15,32);
  return row+(threadIdx.x&16 ? carry : 0u);
}

''' if dpp else ''
    if width==64:
        front='''  const auto partial=scan32(count);
  const auto carry=__shfl(partial,31,64);
  const auto inc=partial+(lane>=32 ? carry : 0u);'''
        back='scan16(sums[lane%16])'
    else:
        front='  const auto inc='+('scan32(count);' if dpp else 'warp_inclusive_sum(lane,count);')
        back='scan32(sums[lane])' if dpp else 'warp_inclusive_sum(lane,sums[lane])'
    body='''SGL_DEVICE BlockRank cache_rank(uint32_t count,uint32_t* sums) {
  constexpr uint32_t width=WIDTH;
  constexpr uint32_t groups=1024/width;
  const auto lane=threadIdx.x%width, group=threadIdx.x/width;
FRONT
  if (lane==width-1) sums[group]=inc;
  __syncthreads();
  const auto prefix=BACK;
  BARRIER
  const auto prior=__shfl(prefix,(group+groups-1)%groups,groups);
  return {inc-count+(group ? prior : 0u),__shfl(prefix,groups-1,groups)};
}

'''.replace('WIDTH',str(width)).replace('FRONT',front).replace('BACK',back).replace(
        'BARRIER','__syncthreads();' if barrier else '// The next sums write is preceded by a separate block barrier.')
    return x[:pos]+scan+body+x[pos:]

current('bj0','bh0 remove trailing barriers from cache-only ranks',tile_rank(bh0,32,False,False))
current('bj1','bh0 row shifts for cache-only ranks',tile_rank(bh0,32,True,True))
current('bj2','bj1 remove redundant cache rank barriers',tile_rank(bh0,32,True,False))
current('bj3','bj2 aggregate per physical wave64',tile_rank(bh0,64,True,False))
current('bj4','bj1 aggregate per physical wave64',tile_rank(bh0,64,True,True))


def partner_short(x,name):
    # Keep our full streaming and repair paths. Import exactly the register
    # selector and its call site from the independently tested short-row branch.
    src=Path('../topk-v2-select/cross/src',name+'.cu').read_text()
    for start,end in [('struct TopKRegister :','struct TopKStreaming :'),
                      ('  __shared__ impl::MaxSmem<Register2::Smem','    Streaming::forward<kPDL, kExactLowIdx>')]:
        assert src.count(start)==src.count(end)==x.count(start)==x.count(end)==1
        x=x[:x.index(start)]+src[src.index(start):src.index(end)]+x[x.index(end):]
    return x

for j,(base,hot) in enumerate((('bh0',bh0),('bg1',bg1))):
    for i,partner in enumerate(('d01','d04','d06')):
        current('bk'+str(3*j+i),base+' with the short selector from cross/'+partner,partner_short(hot,partner))


def fuse_scan(x,selector,repeat=False):
    # Share the existing repair path and encode a proven threshold in slot 2
    # with zero skipped items. The compressed-row format is otherwise unchanged.
    tag='    if (min(n1,n2) >= 8) {'
    begin='    // Reuse the temporary index array'
    end='      // find_threshold already proved'
    def mainloop(src):
        a=src.index('      const uint32_t full=problem.seq_len/kVecSize;',src.index('struct TopKStreaming'))
        b=src.index('      if (tx<problem.seq_len-tail) visit(',a)
        return src[a:b]
    assert x.count(tag)==selector.count(begin)==1
    block=selector[selector.index(begin):selector.index(end)]
    assert block.count(mainloop(selector))==1 and block.count('problem.out[3]=problem.seq_len-left_skip-1;')==1
    block=block.replace(mainloop(selector),mainloop(x)).replace('problem.out[3]=problem.seq_len-left_skip-1;','problem.out[3]=0;')
    if not repeat:
        fallback='if (tx==0) problem.out[2]=problem.out[3]=0;'
        assert block.count(fallback)==1
        block=block.replace(fallback,'''if (tx==0) {
          // The first pass attempted the edge histogram. Avoid repeating it.
          problem.out[1]|=0x40000000;
          problem.out[2]=problem.out[3]=0;
        }''')
    x=x[:x.index(tag)]+block+x[x.index(end):]
    x=x.replace('  const auto bin = hint >> 12;', '  const auto bin = (hint >> 12)&4095u;')
    x=x.replace('  const uint32_t bin = uint32_t(out[1]) >> 12;', '  const uint32_t bin = (uint32_t(out[1]) >> 12)&4095u;')
    x=x.replace('  bool resolved=false;', '''  bool resolved=narrow && (hint>>31);
  if (resolved) threshold=split;  // Uncompressed exact rank from the first scan.''')
    return x.replace('if (narrow && !skip && length>=32768', 'if (!(hint>>30) && narrow && !skip && length>=32768')

az3=vector_probe(refined_direct(ax2,True))
current('bl0','bh0 use az3 edge histogram and allow a second attempt',fuse_scan(bh0,az3,True))
current('bl1','bl0 skip repeated edge pass after a shortfall',fuse_scan(bh0,az3))
current('bl2','bg1 with the az3 upper edge scan',fuse_scan(bg1,az3))
current('bl3','bh0 with the ax2 distributed edge probes',fuse_scan(bh0,ax2))


def sparse_list(x,wave=True,limit=1024):
    # There is no first-bin stash when candidate == hot. Save strict winners
    # beyond a bounded prefix, then sort only this list if the sample is exact.
    x=x.replace('uint32_t different, better;', 'uint32_t different, better, tail_gt;')
    x=x.replace('smem->different = smem->better = 0;', 'smem->tail_gt = smem->different = smem->better = 0;')
    x=x.replace('    bool exclude=false;', '''    bool exclude=false;
    const bool list_ok=candidate==hot && problem.seq_len-left_skip>=262144;''')
    tag='          if (idx<mid) lo=max(lo,idx+1+(val>=sample ? 0u : problem.topk));\n          else hi = min(hi, idx);'
    assert x.count(tag)==1
    x=x.replace(tag,tag+'''
          if (list_ok && idx-left_skip>=4096 && val>sample) {
            const auto slot=atomicAdd(&smem->tail_gt,1u);
            if (slot<LIMIT) problem.out[4+slot]=idx-left_skip;
          }'''.replace('LIMIT',str(limit)))
    tag='            problem.out[2]=static_cast<int32_t>(extract_exact_bin<true>(sample));'
    assert x.count(tag)==1
    x=x.replace(tag,tag+'''
            // At most K exceptions globally implies at least K sample
            // copies in the first 2*K positions. The tie quota fits there.
            const uint32_t distinct=problem.seq_len-left_skip-copies;
            if (list_ok && distinct<=problem.topk && smem->tail_gt<=LIMIT) {
              problem.out[1]|=0x20000000u;
              problem.out[3]=smem->tail_gt;
            }'''.replace('LIMIT',str(limit)))
    tag='    if (selected[0] == -2) {'
    assert x.count(tag)==1
    x=x.replace(tag,tag+'''
      if ((uint32_t(selected[1])&0x20000000u) && threadIdx.x<uint32_t(selected[3]))
        out[4+threadIdx.x]=selected[4+threadIdx.x];''')
    tag='  const uint32_t skip = out[3];'
    assert x.count(tag)==1
    swap='''        __syncthreads();
        smem.packed[tx]=item;
        __syncthreads();
        other=smem.packed[tx^distance];'''
    if wave:
        swap='''        if (distance<64) other=__shfl_xor(item,distance,64);
        else {
'''+''.join('  '+line for line in swap.splitlines(True))+'''
        }'''
    return x.replace(tag,tag+'''
  if (uint32_t(out[1])&0x20000000u) {
    constexpr uint32_t threads=TopKConfig::kBlockSize;
    const uint32_t tx=threadIdx.x;
    const uint32_t tail=skip;
    const uint32_t key=out[2], quota=uint32_t(out[1])&4095u;
    const auto cutoff=__uint_as_float(key^(key>>31 ? 0x80000000u : ~0u));
    uint32_t item=tx<tail ? uint32_t(out[4+tx]) : ~0u;
    unsigned eq=0,gt=0;
#pragma unroll
    for (unsigned j=0;j<4;++j) {
      const float v=in[tx*4+j];
      eq|=unsigned(v==cutoff)<<j;
      gt|=unsigned(v>cutoff)<<j;
    }
    // The block rank barriers ensure every thread has read the metadata
    // and the unsorted tail before the prefix overwrites these output slots.
    const auto rank=block_rank(__popc(eq)+(__popc(gt)<<16),smem.sums);
    uint32_t before=rank.before&65535u;
    uint32_t pos=(rank.before>>16)+min(before,quota);
#pragma unroll
    for (unsigned j=0;j<4;++j) {
      const bool tie=(eq>>j)&1;
      if (((gt>>j)&1) || (tie && before<quota))
        out[pos++]=offset+static_cast<int32_t>(tx*4+j);
      before+=tie;
    }
    // Bitonic sort, padded with UINT_MAX. Prefix and tail outputs are disjoint.
#pragma unroll 1
    for (uint32_t size=2;size<=threads && size/2<tail;size*=2) {
#pragma unroll 1
      for (uint32_t distance=size/2;distance;distance/=2) {
        uint32_t other;
SWAP
        const bool lower=((tx&size)==0)==((tx&distance)==0);
        item=lower ? min(item,other) : max(item,other);
      }
    }
    if (tx<tail) out[TopKConfig::kMaxTopK-tail+tx]=offset+static_cast<int32_t>(item);
    return;
  }'''.replace('SWAP',swap))

bi2=exact_anchor(bh0)
current('bm0','bi2 cache at most 1024 strict tail winners and sort via LDS',sparse_list(bi2,False))
current('bm1','bm0 use wave shuffles within the sorting network',sparse_list(bi2))
current('bm2','bi0 cache at most 1024 strict tail winners',sparse_list(exact_anchor(bg1)))


bj2=tile_rank(bh0,32,True,False)
for i,name in enumerate(('d01','d04','d06')):
    current('bn'+str(i),'bj2 use register selection from cross/'+name,partner_short(bj2,name))
current('bn3','bn1 retain both rank barriers',partner_short(tile_rank(bh0,32,True,True),'d04'))
current('bn4','bn1 single-wave coverage check',cache_sample(partner_short(bj2,'d04'),True))


bn1=partner_short(bj2,'d04')
bo0=fuse_scan(bn1,az3,True)
def dedicated(x,fast=False):
    # The high bit is set only after a full histogram established the exact rank.
    a=az3.index('    if (length-skip==1) {')
    b=az3.index('    repair_small(in, out',a)
    body=az3[a:b].replace('if (length-skip==1)', 'if (uint32_t(out[1])>>31)')
    if fast:
        assert body.count('block_rank(')==1
        body=body.replace('block_rank(','cache_rank(')
    pos=x.index('  const uint32_t skip = out[3];')
    y=x[:pos]+''.join(line[2:] if line.startswith('  ') else line for line in body.splitlines(True))+x[pos:]
    return y.replace('  bool resolved=narrow && (hint>>31);\n  if (resolved) threshold=split;  // Uncompressed exact rank from the first scan.',
                     '  bool resolved=false;')

def compact_probe(x,more):
    start=x.index('      vec_t probe;',x.index('struct TopKStreaming'))
    stop=x.index('    if (refine) {',start)
    y=x[:start]+'''      const auto delta=upper-(__float_as_uint(value)^sign_mask);
      const auto near=__popcll(__ballot(delta<edge_size));
      const auto same=__popcll(__ballot(__float_as_uint(value)==__float_as_uint(sample)));
      refine=same<64 && uint64_t(near)*(problem.seq_len-left_skip)>=32u*problem.topk;
    }
'''+x[stop:]
    if more:
        y=y.replace('const uint32_t idx = left_skip + (2*((tx % 32)/8)+1)*pitch + tx%8;',
                    'const uint32_t idx = left_skip + (2*((tx % 32)/8)+1)*pitch + tx%8 + 8*((tx/32)%2);')
        y=y.replace('Reuse a sampled score and its','Cover sixteen values per stripe. Reuse a score and its')
    return y

bo2=dedicated(bo0,True)
current('bo0','bn1 fuse az3 histogram into the first scan',bo0)
current('bo1','bo0 dedicated emit loop for exact ranks',dedicated(bo0))
current('bo2','bo1 DPP block rank in exact emit',bo2)
current('bo3','bo2 reuse the original sparse probes',compact_probe(bo2,False))
current('bo4','bo3 use all 64 probe lanes',compact_probe(bo2,True))


bl0=fuse_scan(bh0,az3,True)
def select_sgpr(x,n):
    macro=next(l for l in x.splitlines() if l.startswith('#define TOPK_KERNEL '))
    assert 'amdgpu_num_sgpr(80)' in macro
    launch=macro.split(' ',2)[2].replace('amdgpu_num_sgpr(80)',f'amdgpu_num_sgpr({n})')
    tag='TOPK_KERNEL void topk_ragged_kernel('
    assert x.count(tag)==1
    return x.replace(tag,launch+' void topk_ragged_kernel(')

for i,(parent,x,n) in enumerate((('bl0',bl0,84),('bl0',bl0,88),('bl0',bl0,96),
                                 ('bo0',bo0,84),('bo0',bo0,88),('bo0',bo0,96))):
    current('bp'+str(i),f'{parent} change SGPR bound to {n} only for selection',select_sgpr(x,n))


bm1=sparse_list(bi2)
def list_on_long(x,gate):
    # A short row never receives a tail-list marker. Keep its grouped loop
    # free of conditional list writes. Optional mode also disables rank counts.
    a=x.index('      const auto visit =',x.index('struct TopKStreaming'))
    b=x.index('      if (problem.seq_len-left_skip>=262144)',a)
    c=x.index('        constexpr uint32_t group=',b)
    d=x.index('      if (tx<problem.seq_len-tail)',c)
    e=x.index('      const auto total=warp::reduce_sum(hits);',d)
    body=x[a:b].replace('float val, uint32_t idx)', 'float val, uint32_t idx, bool collect_list)').replace(
        'if (list_ok && idx-left_skip>=4096', 'if (collect_list && list_ok && idx-left_skip>=4096')
    if gate:
        body=body.replace('            ++different;\n            better+=val>sample;',
                          '            if (collect_list) { ++different; better+=val>sample; }')
    small=x[c:d].replace('kVecSize+j);','kVecSize+j,false);')
    assert small.count(',false);')==2
    long=x[b:c].replace('kVecSize+j);','kVecSize+j,true);')
    assert long.count(',true);')==1
    tail=x[d:e].replace(',tail+tx);',',tail+tx,problem.seq_len-left_skip>=262144);')
    y=x[:a]+body+long+small+tail+x[e:]
    if gate:
        y=y.replace('if (direct && normal && removed<2048u)',
                    'if (direct && normal && removed<2048u && problem.seq_len-left_skip>=262144)')
    return y

bq0=list_on_long(bm1,False)
bq1=list_on_long(bm1,True)
current('bq0','bm1 remove list writes from the short grouped loop',bq0)
current('bq1','bq0 remove extra rank accounting from short rows',bq1)
current('bq2','bq1 selection SGPR limit 84',select_sgpr(bq1,84))
current('bq3','bq1 short-row register selector d04',partner_short(bq1,'d04'))


def adjacent_anchor(x):
    tag='    const auto anchor = n1 >= n2 ? 8 : second_lane;'
    assert x.count(tag)==1
    return x.replace(tag,'''    // If the first sample is isolated, use the adjacent matching pair
    // in the same bucket. Every accepted interval is still verified.
    const auto second=__shfl(__float_as_uint(value),9,64);
    const auto third=__shfl(__float_as_uint(value),10,64);
    const bool pair_ok=second==third && __shfl(key,9,64)==primary;
    const auto anchor = n1 >= n2 ? (pair_ok ? 9 : 8) : second_lane;''')
current('bq4','bq1 prefer adjacent matching anchor in the primary bin',adjacent_anchor(bq1))
current('bq5','bm1 prefer adjacent matching anchor in the primary bin',adjacent_anchor(bm1))


def half_counts(x):
    a=x.index('  if (narrow && skip && length+pad')
    b=x.index('  bool resolved=false;',a)
    block=x[a:b]
    for old,new in [
      ('smem.packed[tx]=smem.packed[tx+threads]=0;', '''// At most 12288 valid values contribute, so low counts never carry.
    static_assert(4*threads*stripes<65536);
    smem.packed[tx]=0;'''),
      ('atomicAdd(smem.packed+d,1u)', 'atomicAdd(smem.packed+(d>>1),1u<<((d&1u)*16))'),
      ('const auto first=smem.packed[2*tx],second=smem.packed[2*tx+1];',
       '''const auto pair=smem.packed[tx];
    const auto first=pair&65535u,second=pair>>16;''')]:
        assert block.count(old)==1
        block=block.replace(old,new)
    return x[:a]+block+x[b:]

def reuse_masks(x):
    # The cache path requires skip. The long edge probe requires !skip.
    # All edge readers meet at block_rank before emission writes any mask.
    assert x.count('smem.edge[')==3
    return x.replace('  uint32_t edge[2048];\n','  // Reuse edge counters for masks after the block_rank barrier.\n').replace('smem.edge[','smem.packed[')

bn4=cache_sample(bn1,True)
br0=half_counts(bn1)
br1=half_counts(bn4)
current('br0','bn1 two 16-bit counters per cache word',br0)
current('br1','bn4 two 16-bit counters per cache word',br1)
current('br2','br0 load three stripes before atomics',issue_first(br0))
current('br3','bn1 reuse edge storage for masks',reuse_masks(bn1))
current('br4','br0 reuse edge storage for masks',reuse_masks(br0))
current('br5','bn4 reuse edge storage for masks',reuse_masks(bn4))

def cache_emit(x, compact=False, small=False):
    """Stage the sorted result before coalesced writes in the cache path."""
    a=x.index('      auto word=eq|gt;',x.index('  if (narrow && skip && length+pad'))
    b=x.index('      return;',a)
    y=x[a:b]
    old='out[pos++]=offset+static_cast<int32_t>(physical(i));'
    assert y.count(old)==1
    if compact:
        # Reuse smem.packed after the rank barrier. No thread touches it
        # after computing eq and gt. Store logical indices in two bytes.
        body='''      static_assert(stripes*4*threads<=65536);
      using Index16 [[gnu::may_alias]] = uint16_t;
      auto* indices=reinterpret_cast<Index16*>(smem.packed);
'''
        dst='indices[pos++]=static_cast<uint16_t>(i);'
        key='physical(uint32_t(indices[p]))'
    else:
        body='      auto* indices=smem.edge;\n'
        dst='indices[pos++]='+('i;' if small else 'physical(i);')
        key='physical(indices[p])' if small else 'indices[p]'
    return x[:a]+body+y.replace(old,dst)+'''      __syncthreads();
      static_assert(k==threads*2);
#pragma unroll
      for (uint32_t p=tx;p<k;p+=threads)
        out[p]=offset+static_cast<int32_t>('''+key+''');
'''+x[b:]

current('bs0','bn1 stage physical indices in dead edge storage',cache_emit(bn1))
current('bs1','bn1 stage logical indices in dead edge storage',cache_emit(bn1,small=True))
current('bs2','bn1 stage 16-bit logical indices in dead mask storage',cache_emit(bn1,True))
current('bs3','bn4 stage 16-bit logical indices in dead mask storage',cache_emit(bn4,True))
current('bs4','br0 stage 16-bit logical indices in dead mask storage',cache_emit(br0,True))

def disjoint_anchor(x,method):
    tag='    const auto anchor = n1 >= n2 ? 8 : second_lane;'
    assert x.count(tag)==1
    if method=='two':
        head='''    const auto first=__shfl(__float_as_uint(value),8,64);
    const bool match=__shfl(__float_as_uint(value),9,64)==first;
    const bool backup=__shfl(key,10,64)==primary;
    const auto chosen=(!match && backup) ? 10 : 8;'''
    elif method=='vote':
        head='''    const auto bits=__float_as_uint(value);
    const auto next=__shfl_xor(bits,1,64);
    // Only even lanes (0,2,...,30) start disjoint pairs in a probe group.
    const auto pairs=uint32_t(__ballot(bits==next && key==primary))&0x55555555u;
    const auto chosen=(pairs&256u || !pairs) ? 8 : __ffs(pairs)-1;'''
    else:
        assert method=='late'
        head='''    const auto second=__shfl(__float_as_uint(value),10,64);
    const auto third=__shfl(__float_as_uint(value),11,64);
    const auto chosen=(second==third && __shfl(key,10,64)==primary) ? 10 : 8;'''
    return x.replace(tag,head+'''
    const auto anchor = n1 >= n2 ? chosen : second_lane;''')

bt0=disjoint_anchor(bq1,'late')
bt1=disjoint_anchor(bq1,'two')
bt2=disjoint_anchor(bq1,'vote')
current('bt0','bq1 prefer matching pair at lanes 10 and 11',bt0)
current('bt1','bq1 backup for an isolated lane 8 uses lane 10',bt1)
current('bt2','bq1 look for any matching disjoint pair in the primary bin',bt2)
current('bt3','bt0 selection SGPR limit 84',select_sgpr(bt0,84))
current('bt4','bt1 selection SGPR limit 84',select_sgpr(bt1,84))
current('bt5','bt2 selection SGPR limit 84',select_sgpr(bt2,84))

def four_bins(x):
    # Count four adjacent FP32 keys per lane, without enlarging the LDS array.
    a=x.index('  if (narrow && skip && length+pad')
    b=x.index('  bool resolved=false;',a)
    block=x[a:b].replace('limit>=2047u','limit>=4095u').replace('<2048','<4096')
    block=block.replace('smem.packed[tx]=0;', 'smem.packed[tx]=smem.packed[tx+threads]=0;')
    c=block.index('    const auto pair=smem.packed[tx];')
    d=block.index('      __syncthreads();',c)
    block=block[:c]+'''    const auto a=smem.packed[2*tx], b=smem.packed[2*tx+1];
    const uint32_t counts[]={a&65535u,a>>16,b&65535u,b>>16};
    const auto rank=cache_rank(counts[0]+counts[1]+counts[2]+counts[3],smem.sums);
    if (rank.total>=ties_left) {
      uint32_t prior=rank.before;
#pragma unroll
      for (uint32_t j=0;j<4;++j) {
        if (prior<ties_left && prior+counts[j]>=ties_left) {
          smem.digit=upper-(4*tx+j);
          smem.remaining=ties_left-prior;
        }
        prior+=counts[j];
      }
'''+block[d:]
    return x[:a]+block+x[b:]

def moving_window(x,gate):
    # A sampled window only proposes a range. Count both higher scores in
    # the original coarse bucket and all exact keys in the proposed range.
    a=x.index('  if (narrow && skip && length+pad')
    b=x.index('  bool resolved=false;',a)
    block=x[a:b].replace('limit>=2047u','limit>=4095u')
    block=block.replace('uint32_t coverage=0;', 'uint32_t coverage=0,extended=0;').replace(
        'coverage+=__popcll(__ballot(distance<2048));',
        '''coverage+=__popcll(__ballot(distance<2048));
        extended+=__popcll(__ballot(distance<4096));''')
    block=block.replace('if (!tx) smem.digit=coverage*length>=128u*ties_left;',f'''if (!tx) smem.digit=coverage*length>={gate}u*ties_left ? 1u :
                            (extended*length>=192u*ties_left ? 2u : 0u);''')
    block=block.replace('    if (smem.digit) {','''    if (smem.digit) {
    const uint32_t shift=(smem.digit-1u)*2048u;
    uint32_t higher=0;''')
    block=block.replace('const uint32_t d=upper-radix_key(cache[s][j]);',
        '''const uint32_t delta=upper-radix_key(cache[s][j]);
        higher+=delta<shift;
        const uint32_t d=delta-shift;''')
    c=block.index('    const auto rank=cache_rank(first+second,smem.sums);')
    d=block.index('      __syncthreads();',c)
    block=block[:c]+'''    // Each 16-bit sum is bounded by the padded residual length.
    static_assert(4*threads*stripes<65536);
    const auto rank=cache_rank(first+second+(higher<<16),smem.sums);
    const auto needed=ties_left-(rank.total>>16);
    if (needed && needed<=(rank.total&65535u)) {
      const auto prior=rank.before&65535u;
      if (prior<needed && prior+first+second>=needed) {
        const bool next=prior+first<needed;
        smem.digit=upper-shift-(2*tx+uint32_t(next));
        smem.remaining=needed-prior-(next ? first : 0u);
      }
'''+block[d:]
    assert block.count('extended')==3 and block.count('higher')==3
    return x[:a]+block+x[b:]

bu0=four_bins(br0)
bu1=four_bins(br1)
current('bu0','br0 extend packed window to 4096 keys',bu0)
current('bu1','br1 extend packed window to 4096 keys',bu1)
current('bu2','bn4 choose a 2048-key window and recount higher scores',moving_window(bn4,256))
current('bu3','br1 choose a 2048-key window and recount higher scores',moving_window(br1,256))
current('bu4','bn4 prefer the first window with less sampled support',moving_window(bn4,224))
current('bu5','bu1 reject repeated values in the sampled edge',four_bins(half_counts(cache_sample(bn1,True,True,True))))

bs3=cache_emit(bn4,True)
def emit_pair(x):
    a=x.index('#pragma unroll\n      for (uint32_t p=tx;p<k;p+=threads)')
    b=x.index('      return;',a)
    return x[:a]+'''      // Exactly two 16-bit logical positions per 32-bit LDS word.
      const auto pair_word=smem.packed[tx];
      const int32_t result[2]={
        offset+static_cast<int32_t>(physical(pair_word&65535u)),
        offset+static_cast<int32_t>(physical(pair_word>>16))};
      if (!(reinterpret_cast<uintptr_t>(out)&7u)) {
        auto* aligned=__builtin_assume_aligned(out+2*tx,8);
        __builtin_memcpy(aligned,result,sizeof(result));
      } else {
        out[2*tx]=result[0];
        out[2*tx+1]=result[1];
      }
'''+x[b:]

current('bv0','bs3 issue stripe loads before histogram updates',issue_first(bs3))
current('bv1','bs3 issue paired global writes for aligned output',emit_pair(bs3))
current('bv2','bv0 issue paired global writes for aligned output',emit_pair(issue_first(bs3)))
current('bv3','bs3 reuse edge storage for masks',reuse_masks(bs3))
current('bv4','bs3 replace compact indices with full logical indices',cache_emit(bn4,small=True))
current('bv5','bs3 use paired histogram counts',cache_emit(br1,True))
current('bv6','bv5 load all stripes before atomics',cache_emit(issue_first(br1),True))

def stage_long(x,direct):
    # All edge reads precede the block rank. The packed mask array remains
    # separate across spans while the ordered list accumulates in edge[].
    indent='      ' if direct else '    '
    tail='0' if direct else 'skip'
    old='''write_bitmap<words>(result, out, offset-static_cast<int32_t>(rem), start, base + rank.before, split+rem, '''+tail+''');
'''+indent+'''base += rank.total;
'''+indent[:-2]+'''}'''
    assert x.count(old)==1
    body='''// Keep span results in order until the entire row is ready.
static_assert(words==1 && k==threads*2);
uint32_t slot=base+rank.before, remaining=result[0];
while (remaining) {
  const uint32_t logical=start+32*tx+__ffs(remaining)-1-rem;
  smem.edge[slot++]=logical;
  remaining&=remaining-1;
}
base+=rank.total;
'''
    end='''}
__syncthreads();
#pragma unroll
for (uint32_t p=tx;p<k;p+=threads)
  out[p]=offset+static_cast<int32_t>(physical(smem.edge[p]));'''
    return x.replace(old,body.replace('\n','\n'+indent).rstrip()+'\n'+indent[:-2]+end.replace('\n','\n'+indent[:-2]))

bw0=dedicated(fuse_scan(bs3,az3,True),True)
bw1=stage_long(bw0,True)
current('bw0','bo2 with bs3 cache path',bw0)
current('bw1','bw0 stage all direct exact indices in LDS',bw1)
current('bw2','bw1 select SGPR limit 84',select_sgpr(bw1,84))
current('bw3','bs3 stage generic long repair output',stage_long(bs3,False))
current('bw4','bw1 stage generic long repair output too',stage_long(bw1,False))
current('bw5','bo2 stage direct exact indices in LDS',stage_long(bo2,True))

def repeated_anchor(x, fallback, step=8):
    a=x.index('    const auto anchor = n1 >= n2 ? 8 : second_lane;')
    b=x.index('    const auto other =',a)
    old='    const bool equal = min(n1,n2) < 8 && __float_as_uint(sample) == __float_as_uint(problem.in[mid+1]);'
    assert x.count(old)==1
    test='''    // A repeated probe only selects the scan. Rank and run length
    // are always proved by comparing every item before marking the row.
    const auto bits=__float_as_uint(value);
    const auto a8=__shfl(bits,8,64), a9=__shfl(bits,9,64);
    const auto freq8=__popcll(__ballot(bits==a8));
    const auto freq9=__popcll(__ballot(bits==a9 && key==primary));
    const bool popular=n1>=n2 && problem.seq_len-left_skip>=262144 &&
                       max(freq8,freq9)>=LIMIT;
    const int selected=freq8>=freq9 ? 8 : 9;
'''.replace('LIMIT',str(step*2))
    if fallback:
        test+='''    const auto mate=__shfl_xor(bits,1,64);
    const auto pairs=uint32_t(__ballot(bits==mate && key==primary))&0x55555555u;
    const int backup=(pairs&256u || !pairs) ? 8 : __ffs(pairs)-1;
'''
    else:
        test+='    const int backup=8;\n'
    test+='    const auto anchor=n1>=n2 ? (popular ? selected : backup) : second_lane;\n'
    return (x[:a]+test+x[b:]).replace(old,'''    const bool equal=min(n1,n2)<8 && (popular ||
                    __float_as_uint(sample)==__float_as_uint(problem.in[mid+1]));''')

bx0=repeated_anchor(bq1,False)
bx1=repeated_anchor(bq1,True)
current('bx0','bq1 accept nonadjacent support for a long-row anchor',bx0)
current('bx1','bx0 use a disjoint pair if neither candidate has enough support',bx1)
current('bx2','bx1 require support from at least half of the 32 probes',repeated_anchor(bq1,True,16))
current('bx3','bx1 selection SGPR limit 84',select_sgpr(bx1,84))

def striped_probes(x,n,factor):
    assert n in (4,8,16,32,64)
    group=64//n
    old='''const auto pivot=(2*(lane/16)+1)*(length/8);
      const auto i=((pivot+pad)&~3u)-pad+4*(lane%16);'''
    assert x.count(old)==1
    # Smallest length is 4096. Each aligned group is <= half its interval.
    y=x.replace(old,f'''const auto pivot=(2*(lane/{group})+1)*length/{2*n};
      const auto i=((pivot+pad)&~3u)-pad+4*(lane%{group});''')
    return require_coverage(y,factor)

for i,(strips,gate) in enumerate(((8,128),(16,128),(32,128),(64,128),(64,256),(64,288),(16,288))):
    current('by'+str(i),f'bs3 divide the residual into {strips} probe groups and gate at {gate}/256',
            striped_probes(bs3,strips,gate))

def choose_pair(x):
    a=x.index('    const uint32_t counts[]={a&65535u,a>>16,b&65535u,b>>16};')
    b=x.index('      __syncthreads();',a)
    return x[:a]+'''    // Four half-counts combined cannot reach 65536.
    const auto folded=a+b;
    const uint32_t total=(folded&65535u)+(folded>>16);
    const auto rank=cache_rank(total,smem.sums);
    if (rank.total>=ties_left) {
      const uint32_t local=ties_left-rank.before;
      if (local && local<=total) {
        const uint32_t left=(a&65535u)+(a>>16);
        const bool right=local>left;
        const auto first=(right ? b : a)&65535u;
        const uint32_t residual=local-(right ? left : 0u);
        const bool second=residual>first;
        smem.digit=upper-(4*tx+2*uint32_t(right)+uint32_t(second));
        smem.remaining=residual-(second ? first : 0u);
      }
'''+x[b:]

bz0=cache_emit(bu1,True)
bz1=choose_pair(bz0)
current('bz0','bu1 stage compact ordered indices as in bs3',bz0)
current('bz1','bz0 fold packed counts and select the winning pair first',bz1)
current('bz2','bz1 issue stripe reads before histogram updates',issue_first(bz1))
current('bz3','bz1 write aligned index pairs',emit_pair(bz1))
current('bz4','bz2 write aligned index pairs',emit_pair(issue_first(bz1)))
current('bz5','bu1 stage full logical indices in dead edge storage',cache_emit(bu1,small=True))
current('bz6','bz1 distribute the 64 probes and require expected coverage',striped_probes(bz1,64,256))

def vector_emit(x,width,force=False):
    assert width in (2,4)
    a=x.index('#pragma unroll\n      for (uint32_t p=tx;p<k;p+=threads)')
    b=x.index('      return;',a)
    begin='''      // The buffer is always int32-aligned. Preserve the original
      // coalesced scalar path if wider alignment is unavailable.
      constexpr uint32_t width=WIDTH;
      typedef int32_t Group __attribute__((ext_vector_type(WIDTH),may_alias));
      static_assert(sizeof(Group)==width*sizeof(int32_t));
      if (!(reinterpret_cast<uintptr_t>(out)&(sizeof(Group)-1))) {
        if (tx<k/width) {
          Group result;
#pragma unroll
          for (uint32_t j=0;j<width/2;++j) {
            const auto pair=smem.packed[(width/2)*tx+j];
            result[2*j]=offset+static_cast<int32_t>(physical(pair&65535u));
            result[2*j+1]=offset+static_cast<int32_t>(physical(pair>>16));
          }
          reinterpret_cast<QUALIFIERGroup*>(out)[tx]=result;
        }
      } else {
'''.replace('WIDTH',str(width)).replace('QUALIFIER','volatile ' if force else '')
    return x[:a]+begin+''.join('  '+s for s in x[a:b].splitlines(True))+'''      }
'''+x[b:]

for i,(parent,base,width,force) in enumerate((
        ('bs3',bs3,2,False),('bs3',bs3,2,True),('bs3',bs3,4,False),('bs3',bs3,4,True),
        ('bv0',issue_first(bs3),2,False),('bv0',issue_first(bs3),4,False))):
    current('ca'+str(i),f'{parent} explicit '+('volatile ' if force else '')+f'int32x{width} on aligned output',vector_emit(base,width,force))

def selected_edge(x,wide=True,early=False,scramble=False):
    start=x.index('struct TopKStreaming')
    a=x.index('      problem.out[tx]=problem.out[tx+kBlockSize]=0;',start)
    if early:
        stop=x.index('      for_each_input(',a)
        x=x[:a]+x[stop:]
        j=x.index('      smem->hist_vecs[tx] = hist_vec;',start)
        x=x[:j]+'''      problem.out[tx]=problem.out[tx+kBlockSize]=0;
'''+x[j:]
    if not wide:
        return x
    a=x.index('    // Reuse the temporary index array',start)
    b=x.index('    const auto sign_mask=',a)
    x=x[:a]+'''    // Only the refinement path uses selected[] as an LDS histogram.
    constexpr uint32_t edge_size=2048;
'''+x[b:]
    assert 'atomicAdd(problem.out+2+delta,1);' in x
    def pos(i):
        return f'(({i})^(({i})>>5))' if scramble else i
    x=x.replace('atomicAdd(problem.out+2+delta,1);','atomicAdd(&problem.out['+pos('delta')+'],1);')
    a=x.index('    // The two single-hot paths',start)
    x=x[:a]+'''    // Thread zero is the sole reader of bins 0 and 1, and the only
    // writer of the initial marker. Save its pair before either marker
    // path. All other bins remain live until block_rank's barriers.
    const auto i=tx*2;
    const uint32_t first=refine ? problem.out['''+pos('i')+'''] : 0;
    const uint32_t next=refine ? problem.out['''+pos('i+1')+'''] : 0;
'''+x[a:]
    a=x.index('        // The first two edge counters',a)
    b=x.index('          const auto rank=block_rank',a)
    return x[:a]+'''        if (direct || smem->threshold_bin==hot) {
'''+x[b:]

bw2=select_sgpr(bw1,84)
current('cb0','bw2 zero selected with coarse histogram',selected_edge(bw2,False,True))
current('cb1','bw2 reuse both marker slots for 2048 bins',selected_edge(bw2))
current('cb2','cb1 clear edge bins with the main histogram',selected_edge(bw2,True,True))
current('cb3','cb1 xor lane groups into bank selection',selected_edge(bw2,True,False,True))
current('cb4','bw1 zero selected with coarse histogram',selected_edge(bw1,False,True))
current('cb5','bw1 use all 2048 LDS bins',selected_edge(bw1))
current('cb6','bo2 use all 2048 LDS bins',selected_edge(bo2))

def scan_long(x,mask,keep=False):
    # Each subsequent sums write follows at least one independent block
    # barrier: new span mask ready, new radix histogram zeroed, or digit ready.
    targets=['block_rank(count, smem.sums)','block_rank(total,smem.sums)','block_rank(count, smem.sums)']
    locations=[x.index(targets[0],x.index('// Only normal finite thresholds use FP32')),
               x.index(targets[1],x.index('bool resolved=false;')),
               x.index(targets[2],x.index('// A shortfall is not evidence'))]
    for i in (0,2,1):
        if (1<<i)&mask:
            p=locations[i]
            x=x[:p]+('strict_rank' if keep else 'cache_rank')+x[p+len('block_rank'):]
    if keep:
        a=x.index('SGL_DEVICE BlockRank cache_rank')
        b=x.index('\n}',a)+2
        strict=x[a:b].replace('cache_rank','strict_rank').replace(
            '// The next sums write is preceded by a separate block barrier.','__syncthreads();')
        x=x[:b]+'\n\n'+strict+x[b:]
    return x

bw3=stage_long(bs3,False)
for i,(parent,base,mask,keep) in enumerate((
        ('bw3',bw3,1,True),('bw3',bw3,1,False),('bw3',bw3,3,False),('bw3',bw3,7,False),
        ('bs3',bs3,1,False),('bs3',bs3,7,False),('bw2',bw2,7,False))):
    current('cc'+str(i),f'{parent} DPP scan for generic emit'+(' with second barrier' if keep else '')+
            (' and edge histogram' if mask&2 else '')+(' and digit pass' if mask&4 else ''),scan_long(base,mask,keep))

def rare_vote(x,known,method):
    a=x.index('    const auto chosen=(pairs&256u')
    b=x.index('    const auto anchor =',a)
    old='    const bool equal = min(n1,n2) < 8 && __float_as_uint(sample) == __float_as_uint(problem.in[mid+1]);'
    assert x.count(old)==1
    test='''    int chosen=(pairs&256u || !pairs) ? 8 : __ffs(pairs)-1;
    bool popular=false;
    if (!pairs && n1>=n2 && min(n1,n2)<8 && problem.seq_len-left_skip>=262144) {
'''
    if method=='both':
        test+='''      const auto a8=__shfl(bits,8,64),a9=__shfl(bits,9,64);
      const auto freq8=__popcll(__ballot(bits==a8));
      const auto freq9=__popcll(__ballot(bits==a9 && key==primary));
      popular=max(freq8,freq9)>=16;
      if (popular && freq9>freq8) chosen=9;
'''
    elif method=='stride':
        test+='''      const auto across=__shfl_xor(bits,2,64);
      const auto distant=uint32_t(__ballot(bits==across && key==primary))&0x33333333u;
      if (distant) { chosen=__ffs(distant)-1; popular=true; }
'''
    else:
        assert method=='majority'
        test+='''      // If the only two probes considered are different, the vote
      // for a candidate spanning half the samples needs only two ballots.
      const auto a9=__shfl(bits,9,64);
      if (__popcll(__ballot(bits==a9 && key==primary))>=32) {
        chosen=9;
        popular=true;
      } else {
        const auto a8=__shfl(bits,8,64);
        popular=__popcll(__ballot(bits==a8))>=32;
      }
'''
    test+='    }\n'
    criterion='(n1>=n2 ? (pairs!=0 || popular) : __float_as_uint(sample)==__float_as_uint(problem.in[mid+1]))' if known else '(popular || __float_as_uint(sample)==__float_as_uint(problem.in[mid+1]))'
    return (x[:a]+test+x[b:]).replace(old,'    const bool equal=min(n1,n2)<8 && '+criterion+';')

for i,(known,method) in enumerate(((False,'both'),(True,'both'),(True,'stride'),(True,'majority'))):
    current('cd'+str(i),'bt2 on pair miss use '+method+(' and reuse the pair ballot' if known else ''),
            rare_vote(bt2,known,method))

def bank_stage(x,kind):
    expr={'half':'((p&1023u)<<1)|(p>>10)','xor5':'p^(p>>5)','full':'p','full5':'p^(p>>5)'}[kind]
    # Use only one 32-bit access for two half-words with a common bank.
    width=32 if kind.startswith('full') else 16
    a=x.index('      using Index16 [[gnu::may_alias]]')
    b=x.index('      auto word=eq|gt;',a)
    setup=f'''      using Slot [[gnu::may_alias]] = uint{width}_t;
      auto* indices=reinterpret_cast<Slot*>(smem.packed);
      const auto address=[](uint32_t p) {{ return {expr}; }};
'''
    x=x[:a]+setup+x[b:]
    x=x.replace('indices[pos++]=static_cast<uint16_t>(i);','indices[address(pos++)]=static_cast<Slot>(i);')
    if kind=='half':
        a=x.index('      static_assert(k==threads*2);',a)
        b=x.index('      return;',a)
        return x[:a]+'''      static_assert(k==threads*2);
      // The aligned pair holds the same lane in the two output stripes.
      const uint32_t pair=smem.packed[tx];
      out[tx]=offset+static_cast<int32_t>(physical(pair&65535u));
      out[tx+threads]=offset+static_cast<int32_t>(physical(pair>>16));
'''+x[b:]
    return x.replace('physical(uint32_t(indices[p]))','physical(uint32_t(indices[address(p)]))')

for i,(parent,base,kind) in enumerate((('bs3',bs3,'half'),('bs3',bs3,'xor5'),('bs3',bs3,'full'),
                                     ('bs3',bs3,'full5'),('bv0',issue_first(bs3),'half'),
                                     ('bv0',issue_first(bs3),'full5'))):
    current('ce'+str(i),f'{parent} arrange index staging by bank rule {kind}',bank_stage(base,kind))

def banded_counts(x,shift=0,bands=True,split=False):
    a=x.index('    // At most 12288 valid values contribute')
    b=x.index('    __syncthreads();',a)
    expr=f'p^(p>>{shift})' if shift else 'p'
    init='''    // The 4096 bins fit into two half-words per counter. The entire
    // scan covers at most 12288 items, so no cross-field carry is possible.
    static_assert(4*threads*stripes<65536);
    const auto addr=[](uint32_t p) { return '''+expr+'''; };
    smem.packed[tx]=smem.packed[tx+threads]=0;
'''
    if split:
        init+='    smem.edge[tx]=smem.edge[tx+threads]=0;\n'
    x=x[:a]+init+x[b:]
    a=x.index('        if (d<4096) atomicAdd(',a)
    b=x.index('      __syncthreads();',a)
    pairs='smem.packed[addr(2*tx)], b=smem.packed[addr(2*tx+1)]'
    if split:
        pairs='smem.packed[addr(2*tx)]+smem.edge[addr(2*tx)], b=smem.packed[addr(2*tx+1)]+smem.edge[addr(2*tx+1)]'
    base='((tx&32u) ? smem.edge : smem.packed)' if split else 'smem.packed'
    if not bands:
        old='atomicAdd(smem.packed+(d>>1),1u<<((d&1u)*16));'
        assert x.count(old)==1
        return x.replace(old,'atomicAdd('+base+'+addr(d>>1),1u<<((d&1u)*16));').replace(
            'const auto a=smem.packed[2*tx], b=smem.packed[2*tx+1];','const auto a='+pairs+';')
    return x[:a]+'''        if (d<4096) atomicAdd('''+base+'''+addr(d&2047u),1u<<((d>>11)*16));
      }
    }
    __syncthreads();
    const auto a='''+pairs+''';
    const auto rank=cache_rank(a+b,smem.sums);
    const uint32_t upper_count=rank.total&65535u;
    const uint32_t lower=ties_left>upper_count;
    const uint32_t need=ties_left-(lower ? upper_count : 0u);
    const uint32_t shift=lower*16;
    if (need<=((rank.total>>shift)&65535u)) {
      const auto prior_bins=(rank.before>>shift)&65535u;
      const auto local=need-prior_bins;
      if (local && local<=(((a+b)>>shift)&65535u)) {
        const auto first=(a>>shift)&65535u;
        const bool second=local>first;
        smem.digit=upper-(lower*2048+2*tx+uint32_t(second));
        smem.remaining=local-(second ? first : 0u);
      }
'''+x[b:]

bz2=issue_first(bz1)
for i,(s,bands,split) in enumerate(((0,True,False),(5,True,False),(6,True,False),
                                  (5,False,False),(6,False,False),(0,True,True),(0,False,True))):
    current('cf'+str(i),'bz2 '+('pair bins 2048 apart' if bands else 'pair adjacent bins')+
            (f' remap addresses with xor shift {s}' if s else '')+(' with two shards' if split else ''),
            banded_counts(bz2,s,bands,split))

for i,(parent,base,width,force) in enumerate((
        ('bz1',bz1,2,False),('bz1',bz1,4,False),('bz2',bz2,2,False),('bz2',bz2,4,False),
        ('bz2',bz2,4,True),('cf0',banded_counts(bz2),2,False),('cf0',banded_counts(bz2),4,False))):
    current('cg'+str(i),f'{parent} explicit '+('volatile ' if force else '')+f'int32x{width} on aligned output',vector_emit(base,width,force))

def hot_counter(x,mode):
    # A proposal may be wrong. The visit below still accounts for every
    # in-range value, including valid cached keys outside the proposal.
    a=x.index('      if (!tx) smem.digit=coverage*length>=128u*ties_left;')
    s='''      if (!tx) smem.digit=coverage*length>=128u*ties_left;'''
    if mode in ('single','vote','local','lower'):
        choose='upper-radix_key(probes[0])'
        if mode in ('vote','lower'):
            choose='''d0==d1 || d0==d2 ? d0 : d1==d2 ? d1 : d3'''
            s+='''
      const auto d0=upper-radix_key(probes[0]),d1=upper-radix_key(probes[1]);
      const auto d2=upper-radix_key(probes[2]),d3=upper-radix_key(probes[3]);'''
        s+='\n      if (!tx) smem.remaining='+choose+';'
    x=x[:a]+s+x[x.index('\n',a):]
    a=x.index('#pragma unroll\n    for (uint32_t s=0;s<stripes;++s) {\n#pragma unroll',a)
    b=x.index('    __syncthreads();',a)
    old=x[a:b]
    ref='smem.remaining'
    if mode=='wave':ref='__shfl(upper-radix_key(cache[0][0]),0,32)'
    elif mode=='last':ref='4095u'
    elif mode=='thread':ref='upper-radix_key(cache[0][0])'
    code='''    const uint32_t frequent='''+ref+''';
    uint32_t same=0;
'''
    stmt='if (d<4096) atomicAdd(smem.packed+(d>>1),1u<<((d&1u)*16));'
    assert old.count(stmt)==1
    code+=old.replace(stmt,'''same+=d==frequent;
        if (d<4096 && d!=frequent) atomicAdd(smem.packed+(d>>1),1u<<((d&1u)*16));''')
    if mode in ('local','thread'):
        code+='''    if (frequent<4096 && same)
      atomicAdd(smem.packed+(frequent>>1),same<<((frequent&1u)*16));
'''
    else:
        code+='''    const uint32_t amount=warp::reduce_sum(same);
    if (!(tx&31u) && frequent<4096 && amount)
      atomicAdd(smem.packed+(frequent>>1),amount<<((frequent&1u)*16));
'''
    if mode=='lower':
        code='    if (smem.remaining>=2048 && smem.remaining<4096) {\n'+code+'    } else {\n'+old+'    }\n'
    return x[:a]+code+x[b:]

for i,method in enumerate(('single','vote','wave','local','thread','last','lower')):
    current('ch'+str(i),'bz2 aggregate repeated bin via '+method,hot_counter(bz2,method))

cc1=scan_long(bw3,1)
cc3=scan_long(bw3,7)
ci0=issue_first(cc3)
current('ci0','cc3 issue the three cache loads ahead of updates',ci0)
current('ci1','ci0 output aligned int32 pairs',vector_emit(ci0,2,False))
current('ci2','ci0 output aligned int32 quads',vector_emit(ci0,4,False))
current('ci3','cc3 output aligned int32 quads',vector_emit(cc3,4,False))
current('ci4','cc3 volatile output of aligned int32 quads',vector_emit(cc3,4,True))
current('ci5','cc1 with ca5 cache and output',vector_emit(issue_first(cc1),4,False))

def overlap_refine(x,kind):
    a=x.index('    bool refine=false;',x.index('struct TopKStreaming'))
    b=x.index('    if (refine) {',a)
    region=x[a:b]
    test='regular && track && min(n1,n2)<8 && candidate==hot && problem.seq_len>=32768'
    assert region.count(test)==1
    if kind=='early':
        body='''    vec_t probe;
    probe.load(problem.in,problem.seq_len/8+tx%64);
'''
        region=region.replace('      vec_t probe;\n      probe.load(problem.in,problem.seq_len/8+tx%64);\n','')
        x=x[:a]+region+x[b:]
        a=x.index('    const auto candidate =',x.index('struct TopKStreaming'))
        return x[:a]+body+x[a:]
    if kind=='wave':
        p=x.index('    __syncthreads();',x.index('struct TopKStreaming'))
        q=x.index('    // Phase 1:',p)
        assert 'PDLWaitPrimary<kUsePDL>();' in x[p:q]
        # The first wave can score a proposal against the first item's
        # coarse bin. The full block verifies candidate==hot after the barrier.
        setup='''    PDLWaitPrimary<kUsePDL>();
    if (problem.seq_len>=32768 && tx<64) {
      constexpr uint32_t edge_size=2046;
      const auto first=extract_coarse_bin<kHistBits,true>(problem.in[left_skip]);
      const auto sign_mask=first<0x800 ? ~0u : 0x80000000u;
      const auto upper=first<4095u ? repair_boundary(first+1)-1u : 0u;
      bool refine=false;
'''+region[region.index('      vec_t probe;'):region.rindex('    }')]+'''      if (tx==0) smem->bucket_size=uint32_t(refine);
    }
    __syncthreads();

'''
        return x[:p]+setup+x[q:a]+'    const bool refine='+test+' && smem->bucket_size;\n'+x[b:]
    if kind=='guard':
        region=region.replace(test,test+' &&\n        (!equal || __float_as_uint(problem.in[left_skip])!=__float_as_uint(sample))')
    else:
        assert kind=='sample'
        region=region.replace(test,test+' &&\n        (__ballot(__float_as_uint(sample)!=__float_as_uint(value)) ||\n         __float_as_uint(problem.in[left_skip])!=__float_as_uint(sample))')
    return x[:a]+region+x[b:]

for i,kind in enumerate(('early','wave','guard','sample')):
    current('cj'+str(i),'bw2 alternate refinement probe '+kind,overlap_refine(bw2,kind))

def partial_cache(x,guard_count,guard_mask,trim):
    start=x.index('    AlignedVector<float,4> cache[stripes];')
    end=x.index('    __syncthreads();',start)
    chunk=x[start:end]
    i='      const uint32_t i=(s*threads+tx)*4;'
    check='(s*threads+tx)*4>=length+pad'
    clause='\n      if ('+check+') continue;'
    before='#pragma unroll\n      for (uint32_t j=0;j<4;++j) {\n        const uint32_t d=upper-radix_key(cache'
    assert chunk.count(i)==chunk.count(before)==1
    if guard_count and guard_mask:
        chunk=chunk.replace(i,i+clause)
    if guard_count and (not guard_mask or chunk.count('for (uint32_t s=0;s<stripes;++s)')==2):
        chunk=chunk.replace(before,clause.strip('\n')+'\n'+before)
    x=x[:start]+chunk+x[end:]
    if guard_mask:
        a=x.index('      for (uint32_t s=0;s<4;++s) {',start)
        b=x.index('      __syncthreads();',a)
        assert x[a:b].count('if (s<stripes) {')==1
        x=x[:a]+x[a:b].replace('if (s<stripes) {','if (s<stripes && (s*threads+tx)*4<length+pad) {')+x[b:]
    return trim_lds(x) if trim else x

for i,(base,c,m,trim) in enumerate(((cc3,True,False,False),(cc3,False,True,False),(cc3,True,True,False),
                                    (ci0,True,True,False),(cc3,True,True,True),(ci0,True,True,True))):
    current('ck'+str(i),('cc3' if base==cc3 else 'ci0')+f' skip unused vectors count={c} mask={m} trim={trim}',
            partial_cache(base,c,m,trim))

def outside_rank(x,reduce,policy='pair',skip=False):
    # Keep the 2048-key histogram, and allow exactly one additional
    # proposed threshold. Only an exact rank interval authorizes it.
    tag='      if (!tx) smem.digit=coverage*length>=128u*ties_left;'
    assert x.count(tag)==1
    probe='''      const uint32_t probe=upper-radix_key(probes[0]);
      const uint32_t neighbor=upper-radix_key(probes[1]);
      const auto support=__ballot(probe>=2048 && probe<=limit && MATCH);
      uint32_t proposal=0;
      if (__popcll(support)>=8)
        proposal=__shfl(probe,__ffsll(support)-1,64);
      if (!tx) {
        smem.remaining=0;
        smem.digit=proposal ? proposal : uint32_t(coverage*length>=128u*ties_left);
      }'''.replace('MATCH','(probe>>1)==(neighbor>>1)' if policy=='pair' else 'probe==neighbor')
    x=x.replace(tag,probe)
    a=x.index('    AlignedVector<float,4> cache[stripes];')
    p=x.index('#pragma unroll\n    for (uint32_t s=0;s<stripes;++s) {\n#pragma unroll',a)
    q=x.index('    __syncthreads();',p)
    body=x[p:q]
    atom='        if (d<2048) atomicAdd(smem.packed+d,1u);'
    assert body.count(atom)==1
    extra='''        // Low half counts scores strictly above the proposal but
        // outside the histogram. High half counts ties at the proposal.
        support+=uint32_t(d>=2048 && d<proposal)+(uint32_t(d==proposal)<<16);'''
    agg=body.replace(atom,extra+'\n'+atom)
    if reduce:
        agg+='''      const auto group=warp::reduce_sum(support);
      if (!(tx&31u) && group) atomicAdd(&smem.remaining,group);
'''
    else:
        agg+='''      if (support) atomicAdd(&smem.remaining,support);
'''
    region='''    const auto proposal=smem.digit;
    if (__builtin_expect(proposal>=2048,0)) {
      static_assert(stripes*threads*4<65536);
      uint32_t support=0;
'''+agg+'    } else {\n'+body+'    }\n'
    x=x[:p]+region+x[q:]
    before='    const auto rank=cache_rank(first+second,smem.sums);'
    assert x.count(before)==1
    x=x.replace(before,'''    // Load before cache_rank's barrier. The winning thread may
    // overwrite remaining only after every thread has consumed it.
    const auto counts=smem.remaining;
'''+before)
    old='''    if (rank.total>=ties_left) {
      if (rank.before<ties_left && rank.before+first+second>=ties_left) {'''
    assert x.count(old)==1
    x=x.replace(old,'''    const uint32_t greater=rank.total+(counts&65535u);
    const uint32_t needed=ties_left-greater;
    const bool exact=proposal>=2048 && needed && needed<=(counts>>16);
    if (rank.total>=ties_left || exact) {
      if (exact && tx==0) {
        smem.digit=upper-proposal;
        smem.remaining=needed;
      } else if (rank.before<ties_left && rank.before+first+second>=ties_left) {''')
    if skip:
        # When the sampled hot value is exactly next to the window, the
        # general proof is still necessary. Do not special-case the input.
        return vector_emit(x,4,False)
    return x

for i,(reduce,policy,wide) in enumerate(((True,'pair',False),(False,'pair',False),(True,'equal',False),
                                        (False,'equal',False),(True,'pair',True),(False,'pair',True))):
    current('cl'+str(i),f'ci0 extra exact cutoff from {policy} support reduce={reduce} wide={wide}',
            outside_rank(ci0,reduce,policy,wide))

def reload_after_miss(x,gate,wide):
    tag='      if (!tx) smem.digit=coverage*length>=128u*ties_left;'
    assert x.count(tag)==1
    # One candidate from a normal finite bin. Since compression kept all
    # possible top-k items, the masks below include higher bins as well.
    proposal="""      const uint32_t probe=upper-radix_key(probes[0]);
      const auto support=__ballot(probe>=2048 && probe<=limit && probes[0]==probes[1]);
      uint32_t proposal=0;
      if (__popcll(support)>=8 && GATE)
        proposal=__shfl(probe,__ffsll(support)-1,64);
      if (!tx) smem.digit=proposal ? proposal : uint32_t(coverage*length>=128u*ties_left);"""
    x=x.replace(tag,proposal.replace("GATE",gate))
    start=x.index('    AlignedVector<float,4> cache[stripes];')
    loop='#pragma unroll\n    for (uint32_t s=0;s<stripes;++s) {'
    a=x.index(loop,x.index(loop,start)+1)
    b=x.index('      auto* bytes=reinterpret_cast<unsigned char*>(smem.packed);',a)
    c=x.index('      const uint32_t before=both.before&65535u;',b)
    end=x.index('      return;\n    }',c)
    # On a miss the original histogram path reloads scores. This avoids
    # keeping twelve values live across both collective operations.
    pre=x[:start]+"""    const uint32_t proposed=smem.digit;
    if (proposed>=2048) {
"""+x[start:a]+"""      const uint32_t key=upper-proposed;
      const float cut=__uint_as_float(key^mask);
"""+x[b:c]+"""      const uint32_t higher=both.total>>16;
      const uint32_t quota=k-higher;
      if (quota<=(both.total&65535u)) {
"""+x[c:end]+"""      return;
      }
      // Failed rank proposal. All mask consumers reached cache_rank.
      smem.packed[tx]=smem.packed[tx+threads]=0;
      __syncthreads();
    }
"""
    x=pre+x[start:]
    return vector_emit(x,4,False) if wide else x

for i in range(6):
    gate=['true','coverage*length<=288u*ties_left','coverage*length<=248u*ties_left'][i%3]
    current('cm'+str(i),f'ci0 direct mask with full rank proof {gate} wide={i>=3}',reload_after_miss(ci0,gate,i>=3))

def early_compact(x,pack,probe):
    # Test whether processing the compressed row while it is still hot
    # can overlap useful compute with unrelated blocks' streaming loads.
    a=x.index('  constexpr auto threads = TopKConfig::kBlockSize;',x.index('SGL_DEVICE void repair_impl'))
    b=x.index('      static_assert(k==threads*2);',a)
    body=x[a:b]
    h=body.index('  const uint32_t hint = out[1];')
    t=body.index('  const auto physical',h)
    body=body[:h]+'''  constexpr bool narrow=true;
  length-=skip;
  if (!skip || length<2*k || length>12288) return false;
'''+body[t:]
    body=body.replace('  const auto bin = hint >> 12;','''  const auto bin = hint >> 12;
  if (!((bin>0x040 && bin<0x7c0)||(bin>0x840 && bin<0xfbf))) return false;''')
    if not probe:
        p=body.index('    // Reuse the histogram')
        q=body.index('    smem.packed[tx]=',p)
        body=body[:p]+body[q:].replace('    if (smem.digit) {','    {')
    # Four header words must remain live for the independent queue pass.
    # Store either all pairs, or only the eight logical indices behind
    # those words. In both cases word 4 starts on the int32 boundary.
    extract='''      static_assert(k==threads*2);
      if (tx<PAIRS) out[4+tx]=static_cast<int32_t>(smem.packed[tx]);
'''.replace('PAIRS',str(pack//2))
    if pack<2048:
        extract+='''#pragma unroll
      for (uint32_t p=tx;p<k;p+=threads)
        if (p>=FIRST) out[p]=offset+static_cast<int32_t>(physical(uint32_t(indices[p])));
'''.replace('FIRST',str(pack))
    helper='''SGL_DEVICE bool early_compact(const float* in,int32_t* out,uint32_t length,int32_t offset,
                              uint32_t hint,uint32_t split,uint32_t skip,RepairSmem& smem) {
'''+body+extract+'''      return true;
    }
    }
  }
  return false;
}

'''
    p=x.index('template<bool narrow>\nSGL_DEVICE void repair_impl')
    x=x[:p]+helper+x[p:]
    tag='''    if (selected[0] == -2) {
      if (threadIdx.x == 0) {
        out[0] = -2;
        out[1] = selected[1];'''
    assert x.count(tag)==1
    x=x.replace(tag,'''    if (selected[0] == -2) {
      static_assert(sizeof(smem.storage)>=sizeof(impl::RepairSmem));
      const bool early=problem.seq_len > Register4::kMaxSeqLen && selected[1]!=0 &&
          impl::early_compact(score+row_start,out,seq_len,offset,selected[1],selected[2],selected[3],
                             *reinterpret_cast<impl::RepairSmem*>(smem.storage));
      if (threadIdx.x == 0) {
        out[0] = -2;
        out[1] = selected[1] | (int(early)<<24);''')
    p=x.index('  if (skip && length - skip <',x.index('SGL_DEVICE void repair_exact'))
    unpack='''  if (uint32_t(out[1])&(1u<<24)) {
    const auto split=uint32_t(out[2]);
    const auto tx=threadIdx.x;
    const auto pair=tx<PAIRS ? uint32_t(out[4+tx]) : 0u;
    // All packed words and the header must be read before writing any result.
    __syncthreads();
    if (tx<PAIRS) {
#pragma unroll
      for (uint32_t j=0;j<2;++j) {
        const auto i=(pair>>(16*j))&65535u;
        out[2*tx+j]=offset+static_cast<int32_t>(i<split ? i : i+skip);
      }
    }
    return;
  }
'''.replace('PAIRS',str(pack//2))
    return x[:p]+unpack+x[p:]

for i in range(6):
    n=(8,128,2048)[i%3]
    current('cn'+str(i),f'ci0 solve compressed rows in selection pack={n} probe={i<3}',early_compact(ci0,n,i<3))

# Separate the benefit of the fused first pass from the dedicated emit code.
co0=select_sgpr(fuse_scan(ci0,az3,True),84)
co4=stage_long(dedicated(co0,True),True)
def lookup_after_skip(x):
    a=x.index('  if (uint32_t(out[1])>>31) {',x.index('SGL_DEVICE void repair_exact'))
    b=x.index('  const uint32_t skip = out[3];',a)
    c=x.index('  const uint32_t bin = (uint32_t(out[1])',b)
    return x[:a]+x[b:c]+x[a:b].replace('if (uint32_t(out[1])>>31)','if (!skip && (uint32_t(out[1])>>31))')+x[c:]

for i,(name,body) in enumerate([
    ('shared',co0),('shared guard',overlap_refine(co0,'guard')),
    ('shared sample',overlap_refine(co0,'sample')),('shared wave',overlap_refine(co0,'wave')),
    ('dedicated',co4),('dedicated late',lookup_after_skip(co4)),
    ('dedicated late guard',overlap_refine(lookup_after_skip(co4),'guard'))]):
    current('co'+str(i),'ci0 plus exact first-pass rank '+name,body)

ck5=partial_cache(ci0,True,True,True)
def live_words(x,mode):
    # Each byte encodes four entries. Do not use stale bytes
    # from the histogram. Either fill the last word or mask it explicitly.
    a='      const auto z=tx<stripes*threads/4 ? smem.packed[tx] : 0u;'
    b='        bytes[tx+s*threads]=static_cast<unsigned char>(v);'
    assert x.count(a)==x.count(b)==1
    valid='16u*tx<length+pad'
    if mode=='lane':
        return x.replace(a,'      const auto z='+valid+' ? smem.packed[tx] : 0u;')
    if mode=='wave':
        # One wave uses 64 consecutive words. The last wave must initialize
        # all 64 even if only its first vector is partially populated.
        valid='16u*(tx&~63u)<length+pad'
        cover='((tx+s*threads)&~255u)*4<length+pad'
    else:cover='((tx+s*threads)&~3u)*4<length+pad'
    if mode=='mask':
        x=x.replace(b,'        if ((tx+s*threads)*4<length+pad) '+b.strip())
        return x.replace(a,'''      uint32_t z=0;
      if (16u*tx<length+pad) {
        z=smem.packed[tx];
        const auto left=length+pad-16u*tx;
        if (left<=12u) z&=(1u<<(8*((left+3u)/4)))-1u;
      }''')
    x=x.replace(b,'        if ('+cover+') '+b.strip())
    x=x.replace(a,'      const auto z='+valid+' ? smem.packed[tx] : 0u;')
    if mode=='compact':
        p=x.index('      const auto z='+valid)
        q=x.index('      const auto both=cache_rank',p)
        x=x[:p]+'''      uint32_t eq=0,gt=0;
      if (16u*tx<length+pad) {
        const auto z=smem.packed[tx];
        eq=compact(z);
        gt=compact(z>>4);
      }
'''+x[q:]
    return x
for i,mode in enumerate(('lane','word','wave','mask','compact')):
    current('cp'+str(i),'ck5 trim inactive LDS mask words '+mode,live_words(ck5,mode))
current('cp5','ck5 output aligned int32 quads',vector_emit(ck5,4,False))
current('cp6','cp1 output aligned int32 quads',vector_emit(live_words(ck5,'word'),4,False))

def load_header(x,vector,barrier):
    # A single writer owns each output row. The first block barrier of
    # each successful path follows all header reads and precedes all stores.
    x=single(mark(x))
    a=x.index('template<bool narrow>\nSGL_DEVICE void repair_impl')
    b=x.index('// The compacted row',a)
    start=x.index('SGL_DEVICE void repair_exact',b)
    end=x.index('\n}\n#endif',start)
    decl='RepairSmem& smem) {'
    new='RepairSmem& smem,uint32_t hint,uint32_t split,uint32_t skip) {'
    compact=x[a:b].replace(decl,new).replace('  const uint32_t hint = out[1];\n  const uint32_t split = out[2], skip = out[3];\n','')
    exact=x[start:end].replace(decl,new).replace('  const uint32_t skip = out[3];\n','')
    exact=exact.replace('out[2]','split').replace('uint32_t(out[1])','hint').replace(
        'length, offset, smem);','length, offset, smem,hint,split,skip);')
    assert 'out[1]' not in compact+exact and 'out[2]' not in compact+exact
    x=x[:a]+compact+x[b:start]+exact+x[end:]
    j=x.index('    // The compact queue contains only marked rows.',x.index('TOPK_KERNEL void topk_repair_kernel'))
    k=x.index('    const auto start = params.row_starts',j)
    header='''    // Use the same header for the scan predicate and the rank hint.
    // Output offsets need only be int32 aligned.
    uint32_t header[4];
    if (!(reinterpret_cast<uintptr_t>(out)&15u))
      __builtin_memcpy(header,__builtin_assume_aligned(out,16),16);
    else
      __builtin_memcpy(header,out,16);
    if (scan && static_cast<int32_t>(header[0])!=-2) return;
''' if vector else '''    if (scan && out[0]!=-2) return;
    const uint32_t header[4]={0u,uint32_t(out[1]),uint32_t(out[2]),uint32_t(out[3])};
'''
    x=x[:j]+header+x[k:]
    x=x.replace('params.out_offsets[row], smem);','params.out_offsets[row], smem,header[1],header[2],header[3]);')
    return x if barrier else metadata(x)

for i,(label,variant) in enumerate((
        ('one row per block',single(ck5)),
        ('read marker directly',single(mark(ck5))),
        ('remove redundant header barrier',metadata(single(mark(ck5)))),
        ('scalar header',load_header(ck5,False,False)),
        ('vector header with barrier',load_header(ck5,True,True)),
        ('vector header',load_header(ck5,True,False)),
        ('vector header with early queue exit',load_header(ck5,True,False).replace(
        '  const uint32_t count = params.overflow[0];','  const uint32_t count = params.overflow[0];\n  if (!count) return;')))):
    current('cq'+str(i),'ck5 '+label,variant)

def floor_candidate(base,policy):
    x=reload_after_miss(base,'true',False)
    a=x.index('      if (__popcll(support)>=8 && true)')
    b=x.index('      if (!tx) smem.digit=',a)
    choice={
      'first': 'proposal=__shfl(probe,__ffsll(support)-1,64);',
      'last': 'proposal=__shfl(probe,63-__clzll(support),64);',
      'both': '''const auto first=__shfl(probe,__ffsll(support)-1,64);
        const auto last=__shfl(probe,63-__clzll(support),64);
        proposal=min(first,last);''',
      'all': '''const auto lane_bit=1ull<<(tx&63);
        proposal=(support&lane_bit) ? probe : 0xffffffffu;
#pragma unroll
        for (uint32_t i=32;i;i>>=1) proposal=min(proposal,__shfl_xor(proposal,i,64));''',
      'floor': '''proposal=__shfl(probe,__ffsll(support)-1,64);
        // split is the first discarded score. Use it only to propose
        // a normal threshold. The complete masks still prove the rank.
        const auto floor_delta=upper-radix_key(in[split]);
        if (floor_delta>=2048) proposal=min(proposal,floor_delta);''',
    }[policy]
    return x[:a]+'''      if (__popcll(support)>=8) {
        '''+choice+'''
      }
'''+x[b:]

for i,method in enumerate(('floor','first','floor','last','both','all')):
    current('cr'+str(i),('ci0' if not i else 'ck5')+' direct rank candidate '+method,
            floor_candidate(ck5 if i else ci0,method))

def retain_proposal(x):
    # At one block per row the loop-carried pointers disappear. Recheck
    # whether keeping the first load across a failed guess is affordable.
    first=x.index('    AlignedVector<float,4> cache[stripes];')
    end=x.index('      const uint32_t key=upper-proposed;',first)
    loader=x[first:end]
    assert x.count(loader)==2
    start=x.index('    const uint32_t proposed=smem.digit;')
    return x[:start]+loader+x[start:].replace(loader,'')

cq1=single(mark(ck5))
for i in range(6):
    method=('floor','both','all')[i%3]
    body=floor_candidate(cq1,method)
    if i>=3:body=retain_proposal(body)
    current('cs'+str(i),f'cq1 direct rank candidate {method} keep={i>=3}',body)

def once_compact(pack,probe_weight,retry=False):
    body=early_compact(ck5,pack,probe_weight>0)
    # The selector handled every compressed normal row with a fitting
    # alignment. Even a rejected probe can safely use exact radix fallback.
    if not retry:
        a=body.index('  constexpr uint32_t stripes=3;',body.index('SGL_DEVICE void repair_impl'))
        b=body.index('  bool resolved=false;',a)
        assert 'if (narrow && skip &&' in body[a:b]
        body=body[:a]+'''  // Selection already tested the compressed window. A miss
  // proceeds directly to the exact radix fallback below.
'''+body[b:]
    if probe_weight:
        assert body.count('coverage*length>=128u*ties_left;')==1+retry
        body=body.replace('coverage*length>=128u*ties_left;',f'coverage*length>={probe_weight}u*ties_left;',1)
    return single(mark(body))

for i,(weight,retry) in enumerate([(128,True),(128,False),(0,False),(0,True),(256,False),(320,False)]):
    current('ct'+str(i),f'ck5 early compact single CTA probe={weight} retry={retry}',once_compact(8,weight,retry))

def finish_compact(weight,retry=False,paired=False):
    x=once_compact(8,weight,retry)
    a=x.index('      if (tx<4) out[4+tx]')
    b=x.index('      return true;',a)
    emit='''#pragma unroll
      for (uint32_t p=tx;p<k;p+=threads)
        out[p]=offset+static_cast<int32_t>(physical(uint32_t(indices[p])));
'''
    if paired:
        emit='''      const auto pair=smem.packed[tx];
      out[2*tx]=offset+static_cast<int32_t>(physical(pair&65535u));
      out[2*tx+1]=offset+static_cast<int32_t>(physical(pair>>16));
'''
    x=x[:a]+emit+x[b:]
    a=x.index('  if (uint32_t(out[1])&(1u<<24))')
    b=x.index('  if (skip && length - skip <',a)
    x=x[:a]+x[b:]
    x=x.replace('const bool early=problem.seq_len','const bool early=offset>=0 && problem.seq_len')
    a=x.index('        out[0] = -2;',x.index('const bool early='))
    b=x.index('        const auto slot',a)
    x=x[:a]+'''        // Preserve the coarse-overflow ABI, including count and row IDs.
        // Publish -2 only for rows still awaiting an exact result.
        if (!early) {
          out[0] = -2;
          out[1] = selected[1];
          const bool packed = problem.seq_len > Register4::kMaxSeqLen && selected[1] != 0;
          out[2] = packed ? selected[2] : 0;
          out[3] = packed ? selected[3] : 0;
        }
'''+x[b:]
    a=x.index('    // The compact queue contains only marked rows.')
    b=x.index('    const auto start = params.row_starts',a)
    return x[:a]+'''    // Both the compact list and the scan can contain completed rows.
    // Same-stream launch and a barrier before any repair store are required.
    if (out[0] != -2) return;
'''+x[b:]

for i,(weight,retry,paired) in enumerate([(128,False,False),(0,False,False),(256,False,False),
                                         (320,False,False),(128,True,False),(128,False,True)]):
    current('cu'+str(i),f'ct full early output probe={weight} retry={retry} paired={paired}',
            finish_compact(weight,retry,paired))

def finish_proposal(method,after,retain=False):
    # Reuse the independent proposal generator. Its first match normally
    # returns from a void repair; this helper instead signals completion.
    base=finish_compact(128)
    key='      return true;\n    }'
    assert base.count(key)==1
    direct=floor_candidate(base.replace(key,'      return;\n    }'),method)
    if not after:
        a=direct.index('SGL_DEVICE bool early_compact(')
        b=direct.index('template<bool narrow>\nSGL_DEVICE void repair_impl',a)
        assert direct[a:b].count('      return;')==2
        direct=direct[:a]+direct[a:b].replace('      return;','      return true;')+direct[b:]
        return retain_proposal(direct) if retain else direct
    # Reuse the existing masks. On a histogram miss the sampled threshold
    # is tentative until both full counts prove the top-k rank interval.
    a=direct.index('      const uint32_t probe=upper-radix_key(probes[0]);')
    b=direct.index('    }\n    smem.packed[tx]=',a)
    x=base.replace('      if (!tx) smem.digit=coverage*length>=128u*ties_left;\n',direct[a:b])
    x=x.replace('    if (smem.digit) {','    const auto proposed=smem.digit;\n    if (proposed) {',1)
    x=x.replace('    if (rank.total>=ties_left) {','''    const bool found=rank.total>=ties_left;
    if (found || proposed>=2048) {''',1)
    x=x.replace('''      const float cut=__uint_as_float(smem.digit^mask);
      const uint32_t quota=smem.remaining;''','''      const float cut=__uint_as_float((found ? smem.digit : upper-proposed)^mask);''',1)
    return x.replace('      const uint32_t before=both.before&65535u;', '''      // Compare counts over all retained scores including higher bins.
      // Unsigned subtraction also rejects more than K strictly higher.
      const uint32_t quota=k-(both.total>>16);
      if (quota>(both.total&65535u)) return false;
      const uint32_t before=both.before&65535u;''',1)

for i,(method,after,retain) in enumerate([('first',True,False),('floor',True,False),('both',True,False),
                                          ('floor',False,False),('floor',False,True),('both',False,True)]):
    current('cv'+str(i),f'cu0 exact plateau probe {method} after={after} retain={retain}',
            finish_proposal(method,after,retain))

def finish_wide(proof,keys,pair):
    x=finish_proposal('floor',False,True) if proof else finish_compact(128)
    a=x.index('SGL_DEVICE bool early_compact(')
    b=x.index('template<bool narrow>\nSGL_DEVICE void repair_impl',a)
    body=x[a:b]
    # Allocate a single array for the expanded window. The mask writer
    # reuses it only after all waves pass cache_rank and the digit barrier.
    words=keys//(2 if pair else 1)
    assert words in (2048,4096)
    if words==4096:
        # Keep repair storage unchanged. The selector needs only
        # the wider histogram and rank scratch, not the repair buckets.
        body=body.replace('RepairSmem& smem','SelectWindow& smem')
        body=body.replace('smem.packed','smem.window')
        body='''struct SelectWindow {
  uint32_t window[4096];
  uint32_t sums[TopKConfig::kNumWarps];
  uint32_t digit,remaining;
};

'''+body
        tail=x[b:].replace('sizeof(impl::RepairSmem)','sizeof(impl::SelectWindow)').replace(
             'reinterpret_cast<impl::RepairSmem*>(smem.storage)','reinterpret_cast<impl::SelectWindow*>(smem.storage)')
        x=x[:b]+tail
    arr='smem.window' if words==4096 else 'smem.packed'
    body=body.replace('limit>=2047u',f'limit>={keys-1}u').replace('distance<2048',f'distance<{keys}')
    if words==4096:
        body=body.replace('smem.window[tx]=smem.window[tx+threads]=0;',
             'smem.window[tx]=smem.window[tx+threads]=smem.window[tx+2*threads]=smem.window[tx+3*threads]=0;')
    p=body.index('        if (d<2048) atomicAdd(')
    q=body.index('      __syncthreads();',p)
    add=arr+'+(d>>1),1u<<((d&1u)*16)' if pair else arr+'+d,1u'
    item=arr+'[(items*tx+j)/2]>>((j&1u)*16)&65535u' if pair else arr+'[items*tx+j]'
    body=body[:p]+'''        if (d<KEYS) atomicAdd(ADD);
      }
    }
    __syncthreads();
    static_assert(stripes*4*threads<65536);
    constexpr uint32_t items=KEYS/threads;
    uint32_t counts[items],total=0;
#pragma unroll
    for (uint32_t j=0;j<items;++j) {
      counts[j]=ITEM;
      total+=counts[j];
    }
    const auto rank=cache_rank(total,smem.sums);
    if (rank.total>=ties_left) {
      uint32_t prior=rank.before;
#pragma unroll
      for (uint32_t j=0;j<items;++j) {
        if (prior<ties_left && prior+counts[j]>=ties_left) {
          smem.digit=upper-(items*tx+j);
          smem.remaining=ties_left-prior;
        }
        prior+=counts[j];
      }
'''.replace('KEYS',str(keys)).replace('ADD',add).replace('ITEM',item)+body[q:]
    return x[:a]+body+x[b:]

for i in range(6):
    width=(4096,8192,4096)[i%3]
    current('cw'+str(i),f'early rank width={width} packed={i%3!=2} proposal={i>=3}',
            finish_wide(i>=3,width,i%3!=2))

def sliding_finish(proof,groups,shift,gate):
    # Above-window keys in the same coarse bucket can saturate at zero:
    # all of them precede any nonzero decision. Even a saturated decision
    # must prove its exact rank from both masks before any store.
    x=finish_wide(proof,4096,False)
    a=x.index('  if (narrow && skip && length+pad')
    b=x.index('template<bool narrow>\nSGL_DEVICE void repair_impl',a)
    body=x[a:b].replace('limit>=4095u',f'limit>={4095+shift}u')
    p=body.index('      const auto pivot=')
    q=body.index('      AlignedVector<float,4> probes;',p)
    lanes=64//groups
    body=body[:p]+f'''      // At least 4096 aligned or padded items. Probe only complete vectors.
      const auto pivot=(2*(lane/{lanes})+1)*(length/{2*groups});
      const auto i=((pivot+pad)&~3u)-pad+4*(lane%{lanes});
'''+body[q:]
    p=body.index('      if (!tx) smem.digit=')
    q=body.index('    }\n    smem.window',p)
    proposal='proposal ? proposal : 1u' if proof else '1u'
    body=body[:p]+f'''      if (!tx) {{
        smem.remaining=coverage*length>={gate}u*ties_left ? 0u : {shift}u;
        smem.digit={proposal};
      }}
'''+body[q:]
    body=body.replace('    if (smem.digit) {','''    const uint32_t origin=smem.remaining;
    if (smem.digit) {''',1)
    body=body.replace('        const uint32_t d=upper-radix_key(cache[s][j]);','''        const uint32_t delta=upper-radix_key(cache[s][j]);
        const uint32_t d=max(origin,delta)-origin;''')
    body=body.replace('smem.digit=upper-(items*tx+j);','smem.digit=upper-origin-(items*tx+j);')
    body=body.replace('          smem.remaining=ties_left-prior;\n','')
    body=body.replace('      const uint32_t quota=smem.remaining;\n','')
    p=body.index('      const uint32_t before=both.before&65535u;',body.index('const auto rank=cache_rank(total,smem.sums);'))
    body=body[:p]+'''      // Reject the saturated endpoint if too many are strictly higher.
      const uint32_t quota=k-(both.total>>16);
      if (quota>(both.total&65535u)) return false;
'''+body[p:]
    assert 'upper-origin' in body and 'max(origin,delta)' in body
    return x[:a]+body+x[b:]

for i,(groups,shift,gate) in enumerate([(8,4096,128),(16,4096,192),(64,3072,192),
                                        (8,4096,128),(16,4096,192),(64,3072,192)]):
    current('cx'+str(i),f'movable 4096 bins probes={groups} shift={shift} gate={gate} proof={i>=3}',
            sliding_finish(i>=3,groups,shift,gate))

def finish_progression(x,wide):
    # Only Streaming can publish a full-length skip. This is the same
    # proof of a contiguous solution as in repair_exact.
    start=x.index('      const bool early=offset>=0 && problem.seq_len')
    body='''      const bool consecutive=problem.seq_len>Register4::kMaxSeqLen &&
          selected[1]!=0 && uint32_t(selected[3])==seq_len;
      if (consecutive) {
        const int32_t first=offset+selected[2];
        const auto i=threadIdx.x;
'''
    if wide:
        body+='''        typedef int32_t Quad __attribute__((ext_vector_type(4),may_alias));
        if (!(reinterpret_cast<uintptr_t>(out)&15u)) {
          if (i<kMaxTopK/4) {
            const int32_t base=first+static_cast<int32_t>(4*i);
            reinterpret_cast<Quad*>(out)[i]=Quad{base,base+1,base+2,base+3};
          }
        } else
'''
    body+='''        {
          out[i]=first+static_cast<int32_t>(i);
          out[i+kBlockSize]=first+static_cast<int32_t>(i+kBlockSize);
        }
      }
'''
    x=x[:start]+body+x[start:]
    return x.replace('      const bool early=offset>=0 && problem.seq_len','      const bool early=consecutive || (offset>=0 && problem.seq_len').replace(
      '*>(smem.storage));\n      if (threadIdx.x == 0) {','*>(smem.storage)));\n      if (threadIdx.x == 0) {',1)

cv4=finish_proposal('floor',False,True)
cx3=sliding_finish(True,8,4096,128)
for i,(parent,base,wide) in enumerate([('cv4',cv4,False),('cx3',cx3,False),
                                       ('cu0',finish_compact(128),False),('cx3',cx3,True),
                                       ('cv4',cv4,True),('cw4',finish_wide(True,8192,True),False)]):
    current('cy'+str(i),f'{parent} finish certified consecutive rows quad={wide}',finish_progression(base,wide))
