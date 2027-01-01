from pathlib import Path
import csv,hashlib,collections,itertools,json,zipfile,math
o=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def table(n):
 with (o/n).open(encoding='utf8') as f:return list(csv.DictReader(f))
rs=table('schedule.csv')
fs=table('telemetry-fields.csv')
doc=(o/'WarpDrive61-JSA-preregistration.md').read_text(encoding='utf8')
for s in ['schedule.csv','inputs.json']:assert sha(o/s) in doc
assert len(fs)==318==len({(z['record'],z['field']) for z in fs})
assert len(rs)==92 and sum(len(x['ordered_inputs'].split('|')) for x in rs)==284
assert len(set(x['process'] for x in rs))==92
for name,x in json.loads((o/'inputs.json').read_text()).items():
 p=Path(x['path']) if x['path'].startswith('paper/') else o/x['path']
 assert sha(p)==x['sha256'] and p.stat().st_size==x['bytes']
for k in 'ABC':
 cells=[x for x in rs if x['exp']==k]
 for a,b in zip(cells[::2],cells[1::2]):
  for key in ['block','target_F','ctx_requested','WARP_Q4_HOT_MIB','WARP_Q4_HOT_RESERVE_MIB','output_budget','ordered_inputs']:assert a[key]==b[key]
  assert a['arm']!=b['arm']
 if k!='B':assert sorted(collections.Counter(x['arm'] for x in cells[::2]).values())==[5,5]
 else:
  for n in ['64','128','256']:
   for co in ['development','validation']:
    cb=[x for x in cells if x['output_budget']==n and x['cohort']==co]
    assert len(cb)==6 and all(len(set(y))==3 for y in zip(*(x['ordered_inputs'].split('|') for x in cb[::2])))
D=[x for x in rs if x['exp']=='D']
assert len(set((x['period'],x['arm']) for x in D))==16
assert len(set((a['arm'],b['arm']) for a,b in zip(D,D[1:]) if a['block']==b['block']))==12
assert all(int(x['WARP_Q4_HOT_MIB'])*16//29==int(x['target_F']) for x in rs if x['target_F'])
hl=(o/'highlights.txt').read_text().splitlines()
assert 3<=len(hl)<=5 and max(map(len,hl))<=85
print('PASS 92 processes, 284 requests, 318 field definitions. Prompt and schedule digests verified. D periods and carryover balanced. Highlights lengths',list(map(len,hl)))
print('Word count',len(doc.split()))
