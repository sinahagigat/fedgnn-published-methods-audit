# Starts the E4 main runs in the background, one process per protocol and variant.
# Runs resume where they stopped, so the same command can be given again after a restart.
# Uses the python on PATH (an activated venv) unless E4_PYTHON points to another interpreter.
#   ./tools/run_e4_main.ps1 -Protocols N,R -DataDir data/elliptic
#   ./tools/run_e4_main.ps1 -Protocols NB -Seeds 42-46 -Threads 2 -DataDir data/aml_graph
param(
    [string[]]$Protocols = @("N"),
    [string]$Seeds = "42-61",
    [int]$Threads = 1,
    [string[]]$Variants = @("FedAvg_GCN", "FedGCN_L2_GCN", "FedGTA_GCN", "FedSpray"),
    [string]$DataDir = "data/elliptic"
)

$py = if ($env:E4_PYTHON) { $env:E4_PYTHON } else { "python" }
Set-Location (Split-Path $PSScriptRoot)
New-Item -ItemType Directory -Force logs | Out-Null

foreach ($p in $Protocols) {
    foreach ($v in $Variants) {
        $cmd = "-u main.py --config configs/e4_${p}_main.yaml --data-dir $DataDir --output-dir results/${p}_$v " +
               "--seeds $Seeds --variants $v --threads $Threads --skip-analysis"
        Start-Process -FilePath $py -ArgumentList $cmd -WindowStyle Hidden `
            -RedirectStandardOutput "logs/${p}_$v.log" -RedirectStandardError "logs/${p}_$v.err"
        "started $p $v"
    }
}
