param([Parameter(ValueFromRemainingArguments=$true)][string[]]$RunArguments)
$ErrorActionPreference = 'Stop'
& 'D:\anaconda\envs\AI4Sci\python.exe' (Join-Path $PSScriptRoot 'run_simulation.py') @RunArguments
exit $LASTEXITCODE
