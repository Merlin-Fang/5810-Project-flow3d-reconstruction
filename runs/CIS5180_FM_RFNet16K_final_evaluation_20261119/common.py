"""Local evaluation helpers; no model imports or changes to original artifacts."""
from pathlib import Path
import csv,hashlib,json
ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).resolve().parent
RUN=ROOT/'runs/CIS5180_final_20261118_020617_812125'
OLD=ROOT/'runs/CIS5180_CVAE16K_three_seed_evaluation_20261118_164430'
def read(p):return json.loads(Path(p).read_text())
def write(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('w') as f:json.dump(x,f,indent=2,allow_nan=False,default=lambda v:v.tolist() if hasattr(v,'tolist') else str(v));f.write('\n')
def digest(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
 return h.hexdigest()
def csv_write(p,rows):
 keys=list(dict.fromkeys(k for r in rows for k in r))
 with Path(p).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
