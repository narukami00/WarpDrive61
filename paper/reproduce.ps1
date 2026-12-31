<#
.SYNOPSIS
    Non-destructive reproducibility harness for the WarpDrive61 paper.

.DESCRIPTION
    Rebuilds all data-driven figures and compiles paper/main.pdf from frozen
    archived measurements under paper/data/, or executes fresh GPU benchmark
    suites exclusively into timestamped directories under paper/data/repro_runs/<RunTag>/
    without ever overwriting frozen archived evidence.

.EXAMPLE
    # CPU-only: regenerate computed_exhibits.json, all 5 vector figures, and paper/main.pdf
    .\paper\reproduce.ps1 -Stage paper

    # Dry-run: print resolved commands, binary SHA-256 hashes, and output roots
    .\paper\reproduce.ps1 -Stage all -DryRun

    # Full non-destructive GPU rerun of clean_v2 + post-fix OFAT v2
    .\paper\reproduce.ps1 -Stage clean-v2
#>
[CmdletBinding()]
param(
    [ValidateSet("paper", "figures", "pdf", "manifest", "clean-v2", "post-fix", "roofline", "ablations", "baselines", "longctx", "all")]
    [string]$Stage = "paper",

    [string]$QwenShard1 = "$env:USERPROFILE\.lmstudio\models\huihui-ai\Huihui-Qwen4-35B-A3B-abliterated-GGUF\Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf",
    [string]$QwenShard2 = "$env:USERPROFILE\.lmstudio\models\huihui-ai\Huihui-Qwen4-35B-A3B-abliterated-GGUF\Qwen4-35B-A3B-UD-Q4_K_S-00002-of-00002.gguf",
    [string]$RunTag = (Get-Date -Format "yyyyMMdd_HHmmss"),
    [string]$InputTag = "",
    [Nullable[double]]$StreamGbS = $null,
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Push-Location $RepoRoot

$MtpOverride = 'blk\.([3-9]|[1-4][0-9])\.ffn_(up|down|gate_up|gate)_(ch|)exps=CPU'
$ReproRoot = Join-Path $RepoRoot "paper\data\repro_runs\$RunTag"
$WarpExe = Join-Path $RepoRoot "moe\target\release\warp-qwen4.exe"
$OldVerify = $env:WARP_Q4_VERIFY
$OldProbeSpec = $env:WARP_Q4_PROBE_SPEC
$OldShard1 = $env:WARP_QWEN_SHARD1
$OldShard2 = $env:WARP_QWEN_SHARD2
$env:WARP_QWEN_SHARD1 = $QwenShard1
$env:WARP_QWEN_SHARD2 = $QwenShard2

function Invoke-Checked {
    param([string]$Label, [string]$Exe, [string[]]$ArgList)
    Write-Host "  > [$Label] $Exe $($ArgList -join ' ')" -ForegroundColor DarkGray
    if ($DryRun) { return }
    & $Exe @ArgList
    if ($LASTEXITCODE -ne 0) {
        throw "Command '$Label' failed with exit code $LASTEXITCODE"
    }
}

try {
    if (-not $DryRun -and $Stage -notin @("paper", "figures", "pdf") -and (Test-Path $ReproRoot)) {
        throw "Refusing to reuse existing output directory '$ReproRoot'. Pass a unique -RunTag."
    }
    if ($DryRun) {
        Write-Host "=== DRY RUN (Stage=$Stage, RunTag=$RunTag) ===" -ForegroundColor Yellow
        Write-Host "ReproRoot (fresh GPU outputs): $ReproRoot"
        Write-Host "Note: figures/pdf stages always plot from frozen paper/data/ unless generate_figures.py --data-dir is invoked explicitly."
        if (Test-Path $WarpExe) {
            Write-Host "warp-qwen4.exe SHA-256: $((Get-FileHash $WarpExe -Algorithm SHA256).Hash)"
        }
    }

    if ($Stage -in @("manifest", "clean-v2", "post-fix", "all")) {
        $CleanOut = Join-Path $ReproRoot "clean_v2"
        Write-Host "`n=== [Generate Hardware/GGUF/Prompt SHA-256 Manifest (non-destructive)] ===" -ForegroundColor Cyan
        Invoke-Checked "manifest" "python" @("paper/bench/run_clean_v2.py", "--stage", "manifest", "--out-dir", $CleanOut)
    }

    if ($Stage -in @("roofline", "all")) {
        $RfOut = Join-Path $ReproRoot "roofline.json"
        Write-Host "`n=== [Hardware Roofline Microbenchmark (non-destructive)] ===" -ForegroundColor Cyan
        $RfArgs = @("paper/bench/roofline_bench.py", "--out-path", $RfOut)
        if ($null -ne $StreamGbS) {
            $RfArgs += @("--stream-gb-s", "$StreamGbS")
        } else {
            Write-Host "  Note: pass -StreamGbS <val> from separate pascal/bandwidth.cu stream benchmark to populate GDDR5 stream GB/s." -ForegroundColor DarkGray
        }
        Invoke-Checked "roofline" "python" $RfArgs
    }

    if ($Stage -in @("clean-v2", "all")) {
        $CleanOut = Join-Path $ReproRoot "clean_v2"
        Write-Host "`n=== [Clean v2: Matched Prompts, Elastic Isolation, OFAT v2 & llama.cpp] ===" -ForegroundColor Cyan
        Invoke-Checked "warp-matched" "python" @("paper/bench/run_clean_v2.py", "--stage", "warp-matched", "--out-dir", $CleanOut)
        Invoke-Checked "elastic" "python" @("paper/bench/run_clean_v2.py", "--stage", "elastic", "--out-dir", $CleanOut)
        Invoke-Checked "llama-matched" "python" @("paper/bench/run_clean_v2.py", "--stage", "llama-matched", "--out-dir", $CleanOut)
        Invoke-Checked "post-fix" "python" @("paper/bench/run_clean_v2.py", "--stage", "post-fix", "--out-dir", $CleanOut)
    } elseif ($Stage -eq "post-fix") {
        if ([string]::IsNullOrWhiteSpace($InputTag)) {
            throw "Standalone -Stage post-fix requires -InputTag <priorRunTag> pointing to an existing clean_v2 run (or run -Stage clean-v2 end-to-end)."
        }
        $SrcClean = Join-Path $RepoRoot "paper\data\repro_runs\$InputTag\clean_v2"
        $CleanOut = Join-Path $ReproRoot "clean_v2"
        Write-Host "`n=== [Post-Fix Zero-Spill Speculative, -np 1 Combo & OFAT v2 (InputTag=$InputTag -> RunTag=$RunTag)] ===" -ForegroundColor Cyan
        if (-not $DryRun) {
            if (-not (Test-Path (Join-Path $SrcClean "warp_matched\warp_matched_summary.json"))) {
                throw "Missing prerequisite $SrcClean\warp_matched\warp_matched_summary.json"
            }
            New-Item -ItemType Directory -Force -Path (Join-Path $CleanOut "warp_matched"), (Join-Path $CleanOut "llama_matched") | Out-Null
            Copy-Item (Join-Path $SrcClean "warp_matched\warp_matched_summary.json") (Join-Path $CleanOut "warp_matched\warp_matched_summary.json")
            if (Test-Path (Join-Path $SrcClean "llama_matched\llama_matched_summary.json")) {
                Copy-Item (Join-Path $SrcClean "llama_matched\llama_matched_summary.json") (Join-Path $CleanOut "llama_matched\llama_matched_summary.json")
            }
        } else {
            Write-Host "  > [stage-copy] copy prerequisites from $SrcClean into fresh $CleanOut" -ForegroundColor DarkGray
        }
        Invoke-Checked "post-fix" "python" @("paper/bench/run_clean_v2.py", "--stage", "post-fix", "--out-dir", $CleanOut)
    }

    if ($Stage -in @("baselines", "all")) {
        $BaseOut = Join-Path $ReproRoot "phase1"
        Write-Host "`n=== [Phase 1: Calibrated llama.cpp Server Suite (non-destructive)] ===" -ForegroundColor Cyan
        Invoke-Checked "cuda_80k" "python" @("paper/bench/compare_llamacpp.py", "--mode", "server-suite", "--backend", "cuda", "--ctx", "80000", "--ncmoe", "37", "--load-mode", "none", "--reps", "3", "--out-dir", $BaseOut, "--tag", "cuda_80k")
        Invoke-Checked "cuda_mtp" "python" @("paper/bench/compare_llamacpp.py", "--mode", "server-suite", "--backend", "cuda", "--ctx", "80000", "--ngl", "99", "--ot", $MtpOverride, "--spec-type", "draft-mtp", "--load-mode", "none", "--reps", "2", "--out-dir", $BaseOut, "--tag", "cuda_mtp")
        Invoke-Checked "cuda_ngram" "python" @("paper/bench/compare_llamacpp.py", "--mode", "server-suite", "--backend", "cuda", "--ctx", "80000", "--ncmoe", "37", "--spec-type", "ngram-simple", "--load-mode", "none", "--reps", "2", "--out-dir", $BaseOut, "--tag", "cuda_ngram")
        Invoke-Checked "vk_80k" "python" @("paper/bench/compare_llamacpp.py", "--mode", "server-suite", "--backend", "vulkan", "--ctx", "80000", "--ncmoe", "38", "--load-mode", "none", "--reps", "2", "--out-dir", $BaseOut, "--tag", "vk_80k")
        Invoke-Checked "cuda_120k" "python" @("paper/bench/compare_llamacpp.py", "--mode", "server-suite", "--backend", "cuda", "--ctx", "120000", "--ngl", "40", "--ot", $MtpOverride, "--workloads", "code,source", "--load-mode", "none", "--reps", "2", "--out-dir", $BaseOut, "--tag", "cuda_120k")
    }

    if ($Stage -in @("ablations", "all")) {
        $AblOut = Join-Path $ReproRoot "ablations"
        Write-Host "`n=== [9-Step Cumulative Ablation Ladder (non-destructive)] ===" -ForegroundColor Cyan
        Invoke-Checked "ablations" "python" @("paper/bench/run_phase2_ablations.py", "--out-dir", $AblOut)
    }

    if ($Stage -in @("longctx", "all")) {
        if (-not $DryRun -and -not (Test-Path $WarpExe)) {
            throw "Missing $WarpExe. Build first with: cd moe; .\build.bat qwen4"
        }
        $LongOut = Join-Path $ReproRoot "longctx"
        Write-Host "`n=== [80K & 120K Cumulative Long-Context Probes (non-destructive)] ===" -ForegroundColor Cyan
        if ($DryRun) {
            Write-Host "  > [probe80k] $WarpExe --model $QwenShard1 --qwen4 $QwenShard2 --ctx 80000 --gpu-layers 0 --batch 512 --probe 50000,79900 -n 97" -ForegroundColor DarkGray
            Write-Host "  > [probe120k] $WarpExe --model $QwenShard1 --qwen4 $QwenShard2 --ctx 120000 --gpu-layers 0 --batch 512 --probe 100000,119900 -n 97" -ForegroundColor DarkGray
        } else {
            New-Item -ItemType Directory -Force -Path $LongOut | Out-Null
            $env:WARP_Q4_VERIFY = "1"
            $env:WARP_Q4_PROBE_SPEC = "1"
            & $WarpExe --model $QwenShard1 --qwen4 $QwenShard2 --ctx 80000 --gpu-layers 0 --batch 512 --probe 50000,79900 -n 97 2>&1 | Tee-Object -FilePath (Join-Path $LongOut "warp_probe80k.log")
            if ($LASTEXITCODE -ne 0) { throw "probe80k failed with exit code $LASTEXITCODE" }
            & $WarpExe --model $QwenShard1 --qwen4 $QwenShard2 --ctx 120000 --gpu-layers 0 --batch 512 --probe 100000,119900 -n 97 2>&1 | Tee-Object -FilePath (Join-Path $LongOut "warp_probe120k.log")
            if ($LASTEXITCODE -ne 0) { throw "probe120k failed with exit code $LASTEXITCODE" }
        }
    }

    if ($Stage -in @("figures", "paper", "all")) {
        Write-Host "`n=== [Regenerate All 5 Data-Driven Vector Figures & Ledger from Frozen paper/data/] ===" -ForegroundColor Cyan
        Invoke-Checked "figures" "python" @("paper/figures/generate_figures.py")
    }

    if ($Stage -in @("pdf", "paper", "all")) {
        $Tectonic = Join-Path $RepoRoot "paper\.tools\tectonic.exe"
        if (-not (Test-Path $Tectonic)) { $Tectonic = "tectonic" }
        Write-Host "`n=== [Compile Two-Column LaTeX Manuscript (paper/main.pdf)] ===" -ForegroundColor Cyan
        Invoke-Checked "tectonic" $Tectonic @("-X", "compile", "--keep-intermediates", "--keep-logs", "paper/main.tex")
        if (-not $DryRun) {
            Write-Host "`nCompiled manuscript ready at: paper\main.pdf" -ForegroundColor Green
        }
    }
}
finally {
    if ($null -eq $OldVerify) { Remove-Item Env:WARP_Q4_VERIFY -ErrorAction SilentlyContinue } else { $env:WARP_Q4_VERIFY = $OldVerify }
    if ($null -eq $OldProbeSpec) { Remove-Item Env:WARP_Q4_PROBE_SPEC -ErrorAction SilentlyContinue } else { $env:WARP_Q4_PROBE_SPEC = $OldProbeSpec }
    if ($null -eq $OldShard1) { Remove-Item Env:WARP_QWEN_SHARD1 -ErrorAction SilentlyContinue } else { $env:WARP_QWEN_SHARD1 = $OldShard1 }
    if ($null -eq $OldShard2) { Remove-Item Env:WARP_QWEN_SHARD2 -ErrorAction SilentlyContinue } else { $env:WARP_QWEN_SHARD2 = $OldShard2 }
    Pop-Location
}
