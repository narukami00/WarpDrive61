# Run from PowerShell. Only the optional reference switch starts llama.cpp.
param([switch]$Reference)
$ErrorActionPreference = 'Stop'
Push-Location $PSScriptRoot
try {
    $exe = '.\target\release\pascal.exe'
    $dir = Join-Path 'results' (Get-Date -Format 'yyyyMMdd-HHmmss')
    New-Item -ItemType Directory -Path $dir | Out-Null
    function Invoke-GemmaTrial([string]$Name, [string[]]$Options) {
        & $exe @Options 1> "$dir\$Name.txt" 2> "$dir\$Name.log"
        if ($LASTEXITCODE -ne 0) {throw "Failed $Name, see $dir"}
        Get-Content "$dir\$Name.log"
    }
    Invoke-GemmaTrial 'short' @('--bench','--repeat','3','-n','512')
    $longPrompt = "The following are notes from a classroom writing exercise. " + ("The cat sat on a mat. " * 1270) + "End of notes. Now explain in detail how a CPU executes an instruction. Cover the program counter, decoding, memory, caches, pipelining and branch prediction. Include examples and a glossary."
    Invoke-GemmaTrial 'long' @('--bench','--ctx','12288','-p',$longPrompt,'-n','256')
    Invoke-GemmaTrial 'code' @('--file','code-edit.txt','-n','600')
    Invoke-GemmaTrial 'lookup' @('--file','code-edit.txt','-n','600','--lookup')
    if ((Get-FileHash "$dir\code.txt").Hash -ne (Get-FileHash "$dir\lookup.txt").Hash) {throw "Code responses differ"}
    Write-Host "Code responses matched. Results in $dir"
    if ($Reference) {
        $cache=New-Item -ItemType Directory -Force .\target\driver-cache
        $prevCache=$env:CUDA_CACHE_PATH
        try {
            $env:CUDA_CACHE_PATH=$cache.FullName
            $short="Explain how a CPU executes an instruction in a way that makes sense to a first-year engineering student. Start with a concrete example of two numbers being added, then follow the instruction through the processor. Explain what the program counter does, how the instruction is decoded, how registers are used, and what happens when the data is missing from the cache. After that, compare the simple example with a modern out-of-order CPU. Include a discussion of branch prediction and speculative execution. Use clear section headings and end with a short glossary of technical terms. Give enough detail for someone to build a simple simulator."
            $model=(Get-ChildItem ..\llmfan46\*\*Q4_K_M.gguf).FullName
            function Invoke-ReferenceTrial($message,$ctx,$n,$name){
                $framed="<|turn>user`n"+$message+"<turn|>`n<|turn>model`n"
                & ..\..\llamacpp-runtime\bin-cuda\llama-completion.exe -m $model -ngl 999 -fa on -c $ctx -ub 1024 -b 4096 -t 8 --jinja --temp 0 --simple-io --no-conversation --no-display-prompt --perf -n $n -p $framed 2>&1 | Out-File -Encoding utf8 "$dir\$name.log"
                if ($LASTEXITCODE -ne 0) {throw "Reference failed"}
                Get-Content "$dir\$name.log" | Select-String 'eval time'
            }
            Invoke-ReferenceTrial $short 4096 8 'reference-warmup'
            foreach ($i in 1..3) { Invoke-ReferenceTrial $short 4096 512 "reference-short-$i" }
            Invoke-ReferenceTrial $longPrompt 12288 256 'reference-long'
        } finally {
            $env:CUDA_CACHE_PATH=$prevCache
        }
    }
} finally {
    Pop-Location
}
