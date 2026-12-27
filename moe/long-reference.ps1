param([int]$Records=3702,[int]$Context=102400,[int]$Cpu=38,[int]$Tokens=96,
    [string]$Exe="$PSScriptRoot\..\..\llamacpp-runtime\bin-cuda\llama-completion.exe",
    [string]$Model="$PSScriptRoot\..\peculiar-ragdoll\Cyber-Tiel-Coder-35B-A3B-GGUF-MTP\Cyber-Tiel-Coder-35B-A3B-MTP-UD-Q4_K_XL.gguf")
$ErrorActionPreference='Stop'
Push-Location $PSScriptRoot
try {
    python inventory.py $Records
    if($LASTEXITCODE){throw 'inventory failed'}
    & $Exe --load-mode none -m $Model -ngl 41 -ncmoe $Cpu -c $Context -t 8 `
        -fa on -ub 512 -b 2048 -n $Tokens --temp 0 --jinja --no-conversation `
        --simple-io --perf --no-display-prompt -f "target/framed-$Records.txt" 2>&1 | Tee-Object -FilePath "target/ref-$Records.log"
    if($LASTEXITCODE){throw 'reference failed'}
}finally{Pop-Location}
