# Run on an idle GPU. Model loading and the five optional generation probes
# are excluded from prefill throughput. Output files include full raw timings.
param(
    [switch]$Reference,
    [switch]$NoProbes,
    [ValidateRange(1,3569)][int]$Records=3569
)
$ErrorActionPreference='Stop'
Push-Location $PSScriptRoot
try {
    $dir=Join-Path 'results' ('range-'+(Get-Date -Format 'yyyyMMdd-HHmmss'))
    New-Item -ItemType Directory -Path $dir | Out-Null
    python ledger.py $Records
    if ($LASTEXITCODE -ne 0) {throw 'Could not create the test prompt'}
    $parameters=@('--bench','--ctx','102400','-n','128','--file','target\ledger.txt')
    if (!$NoProbes) {$parameters+='--sweep'}
    & .\target\release\pascal.exe @parameters 2>&1 | Tee-Object -FilePath "$dir\pascal.log"
    if ($LASTEXITCODE -ne 0) {throw 'Pascal benchmark failed'}
    if ($Reference) {
        $old=$env:CUDA_CACHE_PATH
        try {
            $env:CUDA_CACHE_PATH=(New-Item -ItemType Directory -Force target\driver-cache).FullName
            $model=(Get-ChildItem ..\llmfan46\*\*Q4_K_M.gguf).FullName
            & ..\..\llamacpp-runtime\bin-cuda\llama-completion.exe -m $model -ngl 999 -fa on -c 102400 -ub 1024 -b 4096 -t 8 --jinja --temp 0 --simple-io --no-conversation --no-display-prompt --perf -n 128 -f target\framed.txt 2>&1 | Tee-Object -FilePath "$dir\reference.log"
            if ($LASTEXITCODE -ne 0) {throw 'Reference benchmark failed'}
        } finally {$env:CUDA_CACHE_PATH=$old}
    }
    $logs = @("$dir\pascal.log")
    if ($Reference) {$logs += "$dir\reference.log"}
    python summarize-range.py @logs
    if ($LASTEXITCODE -ne 0) {throw 'Could not summarize timings'}
    Write-Host "Results in $dir"
} finally {Pop-Location}
