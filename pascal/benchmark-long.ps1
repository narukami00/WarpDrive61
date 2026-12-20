# Reproduce the synthetic long-context run without writing a prompt file.
$ErrorActionPreference = 'Stop'
$exe = Join-Path $PSScriptRoot 'target\release\pascal.exe'
$longPrompt = "The following are notes from a classroom writing exercise. " + ("The cat sat on a mat. " * 1270) + "End of notes. Now explain in detail how a CPU executes an instruction. Cover the program counter, decoding, memory, caches, pipelining and branch prediction. Include examples and a glossary."
& $exe --ctx 12288 --bench -n 256 -p $longPrompt
exit $LASTEXITCODE
