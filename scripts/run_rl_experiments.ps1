# Train PPO, MAPPO and MAPPO+attention on each layout and seed, then run
# cross-play evaluation (self / other seed / human-BC partner) per layout.
#
# Run from the project root with .venv activated:
#   .\scripts\run_rl_experiments.ps1
#   .\scripts\run_rl_experiments.ps1 -Layouts cramped_corridor -Seeds 0,1 -Steps 1000000
# Finished runs are skipped, so the script can be stopped and restarted.

param(
    [string[]]$Layouts = @("cramped_corridor", "counter_circuit", "soup_coordination"),
    [int[]]$Seeds = @(0, 1),
    [int]$Steps = 2000000,
    [string[]]$Methods = @("ppo", "mappo", "mappo_attn"),
    [int]$EvalEpisodes = 10,
    [string]$HumanBC = "runs/2020_human_bc_baseline/best_policy.pt",
    [string]$HumanBCBalanced = "runs/2020_human_bc_balanced/best_policy.pt"
)

$ErrorActionPreference = "Stop"

$methodArgs = @{
    "ppo"        = @("--critic", "local", "--arch", "cnn")
    "mappo"      = @("--critic", "central", "--arch", "cnn")
    "mappo_attn" = @("--critic", "central", "--arch", "attention")
}

foreach ($layout in $Layouts) {
    $agents = @()
    foreach ($method in $Methods) {
        foreach ($seed in $Seeds) {
            $runDir = "runs/rl/${layout}/${method}_s${seed}"
            $actor = "$runDir/final_actor.pt"
            if (Test-Path $actor) {
                Write-Host "Skipping finished run $runDir"
            } else {
                Write-Host "=== Training $method on $layout (seed $seed) ==="
                New-Item -ItemType Directory -Force $runDir | Out-Null
                python -m rl.ppo --layout $layout --output-dir $runDir --seed $seed `
                    --total-steps $Steps @($methodArgs[$method]) | Tee-Object -FilePath "$runDir/train.log"
                if ($LASTEXITCODE -ne 0) { throw "Training failed: $runDir" }
            }
            $agents += "${method}/s${seed}=sample:$actor"
        }
    }
    $agents += "human_bc=sample:$HumanBC"
    $agents += "human_bc_balanced=sample:$HumanBCBalanced"

    Write-Host "=== Cross-play evaluation on $layout ==="
    python -m rl.evaluate --layout $layout --episodes $EvalEpisodes `
        --output-dir "runs/rl/${layout}/eval" --agents @agents
    if ($LASTEXITCODE -ne 0) { throw "Evaluation failed on $layout" }
}
