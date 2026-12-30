"""Derive queue-boundary inputs with identical prefixes and controlled output alignment."""

from pathlib import Path

s = Path("empty/timed.cu").read_text()
for before, after in [
    (
        "  std::vector<int> sizes=",
        """  const int shift = (mode >= 'd' && mode <= 'f');
  const int target = mode=='a'||mode=='d'?72:mode=='b'||mode=='e'?73:850;
  std::vector<int> sizes=""",
    ),
    ("r>=850", "r>=target"),
    ("std::min(rows,850)", "std::min(rows,target)"),
    ("out(expected.size()+32", "out(expected.size()+32+shift"),
    ("buffer+16,stride", "buffer+16+shift,stride"),
    ("want=j<16||", "want=j<16+shift||"),
    ("expected[j-16]", "expected[j-16-shift]"),
    ("mode,j-16,out[j]", "mode,j-16-shift,out[j]"),
]:
    assert s.count(before) == 1, before
    s = s.replace(before, after)
Path("single/boundary.cu").write_text(s)
