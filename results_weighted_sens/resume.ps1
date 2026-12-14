# Restarts the weighted-loss sensitivity runs. Finished seeds are skipped (resume by default);
# FedSage+ continues from its per-round checkpoint, FedSpray restarts the unfinished seed.
# Does nothing for a job whose process is still running (e.g. after sleep instead of shutdown).
# Uses the python on PATH (an activated venv) unless E4_PYTHON points to another interpreter.
#   powershell -ExecutionPolicy Bypass -File results_weighted_sens/resume.ps1 -DataDir data/elliptic
param([string]$DataDir = "data/elliptic")
$py = if ($env:E4_PYTHON) { $env:E4_PYTHON } else { "python" }
$e4 = Split-Path $PSScriptRoot
New-Item -ItemType Directory -Force "$e4/results_weighted_sens/logs" | Out-Null
$running = (Get-CimInstance Win32_Process -Filter "Name='python.exe'").CommandLine
$jobs = @(@("FedSagePlus_W",4), @("FedSpray_W",1), @("FedSpray_PyGInit_W",1))
foreach ($p in "N","R") { foreach ($j in $jobs) {
  $v = $j[0]; $t = $j[1]; $out = "results_weighted_sens/${p}_$v"
  if ($running | Where-Object { $_ -like "*$out *" }) { "$p $v still running, skipped"; continue }
  $log = "$e4/results_weighted_sens/logs/${p}_$v"
  $cmd = "-u main.py --config results_weighted_sens/configs/e4ws_$p.yaml --data-dir $DataDir --output-dir $out " +
         "--seeds 42-61 --variants $v --threads $t --skip-analysis"
  $pr = Start-Process -FilePath $py -ArgumentList $cmd -WorkingDirectory $e4 -WindowStyle Hidden -PassThru `
        -RedirectStandardOutput "$log.resume.log" -RedirectStandardError "$log.resume.err"
  "$p $v threads=$t pid=$($pr.Id)"
}}
