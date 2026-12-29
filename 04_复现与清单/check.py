"""Check all files listed in the manifest, using the standard library."""
import csv,hashlib
from pathlib import Path
root=Path(__file__).resolve().parents[1]
with (Path(__file__).parent/'文件清单.csv').open(encoding='utf-8-sig') as f:rows=list(csv.reader(f))[1:]
bad=[]
for r in rows:
    p=root/r[0]
    if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest()!=r[-1]:bad.append(r[0])
print(len(rows),'files checked;',len(bad),'errors')
if bad:raise SystemExit(str(bad))
