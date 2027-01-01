"""Stage an offline evidence ZIP. Never modify observations or publish anything."""
import argparse
import hashlib
import json
import re
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SHA = lambda blob: hashlib.sha256(blob).hexdigest()
FROZEN = ("run_stage2.py", "run_diagnostics.py", "telemetry_os.py", "analyze_stage2.py",
          "validate_run.py", "build_stage2_exhibits.py", "generate_figures_s2.py",
          "verify_deposit.py", "build_option_c_deposit.py", "AMENDMENTS.md", "UPSTREAM_ACQUISITION.md")
# Redact at the byte level, including nested JSON strings. Keep original newline
# bytes and captured plan/stream digests. A separate index binds sanitized copies.
SUBS = [
    (rb"(?i)C:[\\/]+Users[\\/]+[^\\/\r\n\"<>]+(?=[\\/])", b"<HOME>"),
    (rb"(?i)F:[\\/]+__Projects[\\/]+_Research[\\/]+Warp Drive 61", b"<ROOT>"),
    (rb"(?i)GPU-[a-f0-9]{8}-[a-f0-9-]{27,}", b"GPU-STUDY"),
    (rb"(?i)boot_\d{7,}", b"boot_STUDY"),
    (rb"(?i)Power Scheme GUID: [0-9a-f-]{36}\s+\([^)]+\)", b"Power Scheme GUID: <PROFILE>"),
]
UNSAFE = re.compile(rb"(?i)(?:[A-Z]:[\\/]+(?:users|__Projects)|GPU-[a-f\d]{8}-|boot_\d{7,}|gh[pousr]_[a-z\d]{25,}|hf_[a-z\d]{30,}|-----BEGIN [A-Z ]*PRIVATE KEY-----)")
def selected():
    yield ROOT / "LICENSE"
    for name in ("Cargo.lock","Cargo.toml","compile.py","build.bat","moe.cu","qwen4.cu","prefill.cu"):
        yield ROOT / "moe" / name
    yield from (ROOT / "moe/src").rglob("*.rs")
    for name in FROZEN:
        yield HERE / name
    for name in ("analyze_stage2_orig_341077e1.py","analyze_stage2.diff"):
        yield HERE / "provenance" / name
    for name in ("computed_exhibits_s2.json","comparisons.jsonl"):
        yield HERE / "analysis" / name
    contract = HERE / "contract"
    yield contract / "SHA256SUMS"
    for line in (contract / "SHA256SUMS").read_text().splitlines():
        digest,name = line.split(maxsplit=1)
        p = contract / name
        if SHA(p.read_bytes()) != digest:
            raise ValueError("Changed contract file " + name)
        yield p
    for item in json.loads((contract / "inputs.json").read_text()).values():
        if item["path"].startswith("paper/"):
            yield ROOT / item["path"]
    for group in ("runs/jsa_s2_v1","runs/jsa_s2_v1_invalid_expB_a1_arm_bug",
                  "pilots/gate0_v1","pilots/gate0_v2","diagnostics/expA_no_ple_prefetch_probe",
                  "diagnostics/expC_state_digest_twin","diagnostics/expD_llama_int_ids_twin"):
        for file in (HERE/group).rglob("*"):
            if file.is_file() and file.suffix in {".bin",".json",".jsonl",".txt"}:
                if file.name=="exp_a_interim.json":
                    continue  # interim analysis, superseded by the complete ledger
                if file.suffix==".bin" and not file.name.endswith(("_input_ids.bin","_output_ids.bin")):
                    raise ValueError("Unexpected binary " + file.name)
                yield file

def build(target, figures):
    if not __debug__:
        raise RuntimeError("Run without -O")
    if target.exists() or target.suffix!=".zip":
        raise ValueError("Choose a new .zip path")
    target.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        tmp=Path(tmp)
        export=tmp/"stage"
        sums={}
        changes={}
        def emit(name,raw):
            path=export/name
            if name in sums or not path.resolve().is_relative_to(export.resolve()):
                raise ValueError("Duplicate or unsafe " + name)
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_bytes(raw)
            sums[name]=SHA(raw)
        for f in sorted(selected()):
            name=f.relative_to(ROOT).as_posix()
            if f.is_symlink() or not f.resolve().is_relative_to(ROOT):
                raise ValueError(name)
            data=f.read_bytes()
            original=SHA(data)
            if f.suffix!=".bin":
                if name.startswith(("paper/jsa_stage2/runs/","paper/jsa_stage2/pilots/","paper/jsa_stage2/diagnostics/")):
                    for pattern,replacement in SUBS:
                        data=re.sub(pattern,replacement,data)
                if UNSAFE.search(data):
                    raise ValueError("Review identifier in "+name)
            if original!=SHA(data):
                changes[name]={"original":original,"public":SHA(data)}
            emit(name,data)
        emit("TRANSFORMATIONS.json",json.dumps(changes,indent=2,sort_keys=True).encode())
        emit("README.md",(HERE/"DEPOSIT.md").read_bytes())
        emit("paper/jsa_stage2/DEPOSIT.md",(HERE/"DEPOSIT.md").read_bytes())
        emit("requirements.txt",b"numpy==2.3.1\nmatplotlib==3.10.7\n")
        emit("SHA256SUMS","".join(f"{sums[k]}  {k}\n" for k in sorted(sums)).encode())
        archive=tmp/"checked.zip"
        with zipfile.ZipFile(archive,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
            for name in sorted(sums):
                entry=zipfile.ZipInfo(name,(2027,1,1,0,0,0))
                z.writestr(entry,(export/name).read_bytes(),compress_type=zipfile.ZIP_DEFLATED)
        clean=tmp/"unpacked"
        with zipfile.ZipFile(archive) as z:
            z.extractall(clean)
        cmd=[sys.executable,"-B","paper/jsa_stage2/verify_deposit.py"]
        subprocess.run(cmd+(["--figures"] if figures else []),cwd=clean,check=True)
        archive.rename(target)
        print(len(sums),"files,",len(changes),"sanitized.",SHA(target.read_bytes()),target)
if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("destination",type=Path)
    cli.add_argument("--figures",action="store_true")
    args=cli.parse_args()
    build(args.destination.resolve(),args.figures)

