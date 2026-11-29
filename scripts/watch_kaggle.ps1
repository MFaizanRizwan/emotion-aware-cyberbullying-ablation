# Live view of the Kaggle run's Python output (stdout/stderr), streamed like `tail -f`.
#   powershell -ExecutionPolicy Bypass -File scripts\watch_kaggle.ps1
# Ctrl+C stops watching only; the Kaggle run keeps going.
param([string]$Kernel = "muhammadfaizanrizwan/emotion-aware-ablation")

$kaggle = Join-Path $PSScriptRoot "..\..\..\cyberbullying-research\.venv\Scripts\kaggle.exe"
if (-not (Test-Path $kaggle)) { $kaggle = "kaggle" }

& $kaggle kernels status $Kernel
& $kaggle kernels logs $Kernel --follow
