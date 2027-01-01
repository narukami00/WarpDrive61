from pathlib import Path
import csv,json,hashlib,random,itertools,collections
out=Path(__file__).resolve().parent
orig=Path('paper/data/clean_v2/prompts')
gen=out/'stimuli'
gen.mkdir(exist_ok=True)
h=lambda b:hashlib.sha256(b).hexdigest()
src={p.stem:p.read_bytes() for p in orig.glob('*.txt')}
a=src['needle50k'].split(b'\n')
assert a[2].startswith(b'Log ') and sum(x.startswith(b'Log ') for x in a)==2776
mid=b'\n'.join(a[:2+1917]+a[2+2776:])
assert mid.count(b'\nLog ')==1917
new={'juniper1917':mid,'hold_code':b'Write a Python function that returns contiguous runs of equal values as (value, count) tuples. Include three assert tests covering an empty list, a singleton, and repeated nonadjacent values. Return only Python code.'}
body="""from collections import Counter
from pathlib import Path
import sys


def read_paths(paths):
    for path in paths:
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            name = line.strip()
            if name and not name.startswith("#"):
                yield name


def rank(paths, limit=12):
    counts = Counter(read_paths(paths))
    return sorted(counts.items(), key=lambda pair: (-pair[1], pair[0]))[:limit]


def main(args):
    if not args:
        raise SystemExit("Provide one or more input lists")
    for label, count in rank(args):
        print(f"{count} | {label}")


if __name__ == "__main__":
    main(sys.argv[1:])
"""
new['hold_edit']=('Rename the function rank to top_labels and update every call. Return the entire Python file with only these changes. Preserve formatting. No Markdown or explanation.\n\n'+body).encode()
new['hold_source']=('Review the following generated Python library. Explain how missing keys, ties and empty inputs are handled and give two concise test cases. Do not rewrite the code.\n\n'+'\n'.join(f"""def select_{i:02d}(rows):
    eligible = [r for r in rows if r.get("active", True) and r.get("load", 0) <= {10+i}]
    return min(eligible, key=lambda r: (r.get("cost", {20+i}), r.get("id", "")), default=None)
""" for i in range(24))).encode()
for k,b in new.items():(gen/(k+'.txt')).write_bytes(b)
manifest=json.loads((orig.parent/'manifest.json').read_text())
assert all(h(b)==manifest['prompts'][k]['sha256'] for k,b in src.items())
inputs={k:{'path':('stimuli/' if k in new else orig.as_posix()+'/')+k+'.txt','sha256':h(b),'bytes':len(b)} for k,b in {**src,**new}.items()}
(out/'inputs.json').write_text(json.dumps(inputs,indent=2)+'\n')
rows=[]
def row(e,block,idx,arm,c,f,mb,cap,ps,group):
 rows.append([len(rows)+1,e,block,idx,arm,c,f,mb,(112 if arm=='warp_ord' else 256) if mb else '',cap,'|'.join(ps),group])
def run2(e,pair,ps,n,idx,arms,c,f,mb,group):
 for j,arm in enumerate(arms,1):row(e,pair,j,arm,c,f,mb,n,ps,group)
def rand(e):return random.Random(int(h(('WarpDrive61-JSA-v1/'+e).encode()),16))
def paired(e,arms,ps,ctx,f,mb):
 r=rand(e)
 first=[0]*5+[1]*5
 r.shuffle(first)
 orders=[]
 for i in range(10):
  if i%4==0:
   base=ps[:];r.shuffle(base)
  orders.append(base[i%4:]+base[:i%4])
 for i,x in enumerate(first):
  run2(e,i+1,orders[i],64,i,arms[::-1] if x else arms,ctx,f,mb,'primary')
paired('A',['off','on'],['mixed','source','code','juniper1917'],120000,939,1702)
for cohort,ps in [('development',['code','edit','source']),('validation',['hold_code','hold_edit','hold_source'])]:
 r=rand('B/'+cohort)
 base=ps[:];r.shuffle(base)
 for i in range(3):
  ns=[64,128,256];r.shuffle(ns)
  for n in ns:
   j=[64,128,256].index(n)
   arms=['ordinary','spec']
   if (i+j+(cohort=='validation'))%2:arms.reverse()
   k=(i+j)%3
   run2('B',cohort[0]+str(i+1)+'-'+str(n),base[k:]+base[:k],n,i,arms,80000,1402,2542,cohort)
paired('C',['trace','replay'],['mixed','source','code','edit'],80000,1402,2542)
arms=['warp_ord','warp_spec','llama_std','llama_mtp']
rand('D').shuffle(arms)
for i,order in enumerate([[0,1,3,2],[1,2,0,3],[2,3,1,0],[3,0,2,1]],1):
 for j,x in enumerate(order,1):
  warp=arms[x].startswith('warp')
  row('D',i,j,arms[x],80000,(1509 if arms[x]=='warp_ord' else 1402) if warp else '',(2736 if arms[x]=='warp_ord' else 2542) if warp else '',97,['needle50k'],'matched')
with (out/'schedule.csv').open('w',newline='') as f:
 w=csv.writer(f); w.writerow(['process','exp','block','period','arm','ctx_requested','target_F','WARP_Q4_HOT_MIB','WARP_Q4_HOT_RESERVE_MIB','output_budget','ordered_inputs','cohort']);w.writerows(rows)
assert all(int(a[7]/1.8125)==a[6] for a in rows if a[6])
for e in 'ABCD':
 xs=[x for x in rows if x[1]==e];print(e,len(xs),sum(len(x[-2].split('|')) for x in xs),collections.Counter(x[4] for x in xs if x[3]==1))
 if e!='D':
  for a,b in zip(xs[::2],xs[1::2]):
   assert a[2]==b[2] and a[4]!=b[4] and a[5:]==b[5:]
   assert int(a[7]/1.8125)==a[6]
print(len(rows),h((out/'schedule.csv').read_bytes()),h((out/'inputs.json').read_bytes()))

