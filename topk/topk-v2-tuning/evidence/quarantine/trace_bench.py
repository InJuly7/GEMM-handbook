"""Generate a trace-only driver. Explicitly release GPU objects and flush validation output."""
from pathlib import Path
s=Path('src/u3.cu').read_text()
pos=s.rindex('  }\n  return 0;')
print(s[:pos]+'''    HIP(hipEventDestroy(mid));
  }
  HIP(hipEventDestroy(a)); HIP(hipEventDestroy(b));
  HIP(hipDeviceSynchronize());
  HIP(hipFree(buffer)); HIP(hipFree(p.overflow)); HIP(hipFree(p.scores));
  HIP(hipFree(const_cast<int*>(p.seq_lens)));
  HIP(hipFree(const_cast<int*>(p.row_starts)));
  HIP(hipFree(const_cast<int*>(p.out_offsets)));
  fflush(stdout);
  HIP(hipDeviceReset());
  return 0;
}''')
