"""Verify a fresh extraction without original drive paths, network or inference."""
import csv, hashlib, json, math, os, subprocess, sys, tempfile
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
def require(ok,detail):
    if not ok: raise ValueError(str(detail))
def read(f):return f.read_text(encoding="utf-8-sig")
def obj(f):return json.loads(read(f))
def records(f):return [json.loads(s) for s in read(f).splitlines() if s.strip()]
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def run(tool,*args):
    subprocess.run([sys.executable,"-B",str(HERE/tool),*args],cwd=ROOT,check=True)

def compare(x,y,key):
    if isinstance(x,dict):
        require(isinstance(y,dict) and x.keys()==y.keys(),key)
        for k in x:compare(x[k],y[k],key+"."+k)
    elif isinstance(x,list):
        require(isinstance(y,list) and len(x)==len(y),key)
        for n,(u,v) in enumerate(zip(x,y)):compare(u,v,f"{key}[{n}]")
    elif isinstance(x,float):
        require(math.isclose(x,y,abs_tol=1e-10,rel_tol=1e-12),key)
    else:require(x==y,key)

def verify(figures):
    require(__debug__,"Remove -O for verification")
    changes=obj(ROOT/"TRANSFORMATIONS.json")
    for line in read(ROOT/"SHA256SUMS").splitlines():
        h,path=line.split(maxsplit=1)
        f=ROOT/path
        require(f.resolve().is_relative_to(ROOT) and sha(f)==h,path)
    def original(f):
        change=changes.get(f.relative_to(ROOT).as_posix())
        if change:
            require(sha(f)==change["public"],f)
            return change["original"]
        return sha(f)
    run("contract/validate.py")
    run("validate_run.py","--self-test")
    keep=HERE/"runs/jsa_s2_v1"
    invalid=HERE/"runs/jsa_s2_v1_invalid_expB_a1_arm_bug"
    run("validate_run.py","--run-dir",keep)
    schedule=list(csv.DictReader(read(HERE/"contract/schedule.csv").splitlines()))
    manifest,=records(keep/"manifest.jsonl")
    for name,k in [("contract/schedule.csv","schedule"),("contract/inputs.json","input_manifest"),
                   ("contract/WarpDrive61-JSA-preregistration.md","contract"),
                   ("provenance/analyze_stage2_orig_341077e1.py","analysis")]:
        require(sha(HERE/name)==manifest[k+"_sha256"],name)
    ids={}
    inputs=obj(HERE/"contract/inputs.json")
    for folder,count in [(keep,92),(invalid,36)]:
        dirs=sorted(p for p in folder.glob("p*") if p.is_dir())
        require(len(dirs)==count,folder)
        expected=range(1,93) if folder==keep else range(21,57)
        for ix,p in zip(expected,dirs):
            row=schedule[ix-1]
            events=records(p/"events.jsonl")
            proc,=[z for z in events if z["record"]=="process"]
            attempt="a2" if row["exp"]=="B" and folder==keep else "a1"
            require(all(str(z["process_id"])==str(ix) and z["attempt_id"]==attempt for z in events),p)
            require(proc["arm"]==row["arm"] and proc["experiment"]==row["exp"],p)
            if folder==invalid:
                require(proc["spec_enabled"] and proc["mtp_loaded"] and proc["copy_enabled"],p)
            if (p/"row.json").exists():
                require(original(p/"row.json")==json.loads(proc["resolved_config_json"])["plan_sha256"],p)
                proc=records(p/"process_meta.jsonl")[0]
            for stream in ("stdout","stderr"):
                require(original(p/(stream+".txt"))==proc[stream+"_sha256"],p)
            requests=[z for z in events if z["record"]=="request"]
            require([z["input_name"] for z in requests]==row["ordered_inputs"].split("|"),p)
            for z in requests:
                name=z["input_name"]
                require(z["body_sha256"]==inputs[name]["sha256"] and z["input_ids_sha256"]==ids.setdefault(name,z["input_ids_sha256"]),p)
                for kind,n in (("input","prompt_ids_n"),("output","emitted_n")):
                    file=p/Path(z[kind+"_ids_path"].replace("\\","/")).name
                    require(file.stat().st_size==4*z[n] and sha(file)==z[kind+"_ids_sha256"],file)
    with tempfile.TemporaryDirectory() as td:
        out=Path(td)
        run("build_stage2_exhibits.py","--out-dir",out)
        ledger="computed_exhibits_s2.json"
        stats=obj(out/ledger)
        compare(obj(HERE/"analysis"/ledger),stats,ledger)
        data=records(out/"comparisons.jsonl")
        compare(records(HERE/"analysis/comparisons.jsonl"),data,"comparisons")
        require(len(data)==910 and stats["exp_C"]["untimed_4task_state_twin"]["pass"] is False,"unexpected ledger")
        require(stats["exp_C"]["alignment"]["total_verify_events"]==800 and stats["exp_C"]["alignment"]["total_rejections"]==450,"C alignment")
        if figures:
            os.environ["MPLCONFIGDIR"]=str(out/"mpl")
            run("generate_figures_s2.py","--data",out/ledger,"--out-dir",out/"plots")
            require(len(list((out/"plots").glob("*.pdf")))==6,"figure count")
    print("PASS: 92 processes, 284 requests, 36 invalid launches kept separate, 910 comparisons, C digest failure preserved.")
if __name__=="__main__":verify("--figures" in sys.argv)

