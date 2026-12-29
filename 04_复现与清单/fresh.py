"""Create a source-only experiment root. No training or overwrite."""
from pathlib import Path
import shutil,sys
root=Path(__file__).resolve().parents[1]/'03_Project'
dest=Path(sys.argv[1]).resolve()
if dest.is_relative_to(root.parent):raise SystemExit('Choose a path outside the archive')
dest.mkdir(parents=True,exist_ok=False)
for s in root.rglob('*'):
    rel=s.relative_to(root)
    if not s.is_file():continue
    if rel.as_posix()=='vineppo/results/standard_analysis/combined.csv' or (
        not any(x.startswith('results') for x in rel.parts[:-1])
        and (s.suffix in {'.py','.cpp','.cmd','.md','.txt','.in','.ipynb'} or rel.parts[0]=='configs')):
        p=dest/rel
        p.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(s,p)
print(dest)
