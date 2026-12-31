"""Keep the two rows that chose the first and last greedy ids for each fixture."""
import sys
from pathlib import Path
import numpy as np
family=sys.argv[1]
root=Path(sys.argv[2])/f"{family}-f16"
a=np.fromfile(root/"run-0.f32","<f4").reshape(32,-1)
ids=(root/"run-0.ids").read_text().splitlines()
assert list(a.argmax(1))==list(map(int,ids[1].split()))
a[[0,-1]].tofile(f"{family}_logits.f32")
Path(f"{family}_tokens.txt").write_text("\n".join(l.strip() for l in ids)+"\n")
