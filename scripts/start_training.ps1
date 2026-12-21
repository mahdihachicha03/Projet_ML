# Start (or resume) all RL training and evaluation in its own window.
#
#   .\scripts\start_training.ps1
#
# Safe to run again at any time, e.g. after a shutdown or crash: finished runs
# are skipped and interrupted runs continue from their last checkpoint
# (saved about every minute). Progress: runs\rl\queue.log, or
#   .\.venv\Scripts\python.exe -m rl.run_queue --list
# To stop: close the "RL training" window (progress is kept).

$root = Split-Path -Parent $PSScriptRoot
$python = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path $python)) { throw "Virtual environment not found: $python" }

$command = "`$Host.UI.RawUI.WindowTitle = 'RL training'; Set-Location '$root'; & '$python' -m rl.run_queue"
Start-Process powershell -ArgumentList "-NoExit", "-ExecutionPolicy", "Bypass", "-Command", $command -WindowStyle Minimized
Write-Host "Training started in a minimized window titled 'RL training'."
Write-Host "Check progress with: .\.venv\Scripts\python.exe -m rl.run_queue --list"
