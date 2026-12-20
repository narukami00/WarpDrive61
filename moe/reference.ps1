# Run separately from benchmark.py on the same idle GPU. Only the reference
# measurement invokes llama.cpp. Use the local short-context placement.
param(
    [switch]$Preload,
    [string]$Exe = "$PSScriptRoot\..\..\llamacpp-runtime\bin-cuda\llama-completion.exe",
    [string]$Model = "$PSScriptRoot\..\peculiar-ragdoll\Cyber-Tiel-Coder-35B-A3B-GGUF-MTP\Cyber-Tiel-Coder-35B-A3B-MTP-UD-Q4_K_XL.gguf"
)
$ErrorActionPreference='Stop'
Push-Location $PSScriptRoot
try {
    New-Item -ItemType Directory -Force target | Out-Null
    $prompt='Write a self-contained Python function that merges overlapping intervals, then add five unit tests. Explain time complexity. Use Markdown code blocks.'
    $text="<|im_start|>user`n$prompt<|im_end|>`n<|im_start|>assistant`n<think>`n`n</think>`n`n"
    $options = @()
    $log = "target/reference.log"
    if ($Preload) { $options += @("--load-mode", "none"); $log = "target/reference-preloaded.log" }
    & $Exe @options -m $Model -ngl 41 -ncmoe 34 -c 8192 -t 8 -n 128 --temp 0 --jinja --no-conversation --simple-io --perf --no-display-prompt -p $text 2>&1 | Tee-Object -FilePath $log
    if($LASTEXITCODE -ne 0){throw 'Reference run failed'}
} finally {Pop-Location}
