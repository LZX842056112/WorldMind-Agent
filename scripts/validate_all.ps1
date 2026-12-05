param(
    [string]$Python = '.\.venv\Scripts\python.exe',
    [ValidateRange(1,100)][int]$Episodes = 2,
    [ValidateRange(8,1000)][int]$TrainEpisodes = 24,
    [ValidateRange(8,1000)][int]$ValidationEpisodes = 8,
    [ValidateRange(8,1000)][int]$HoldoutEpisodes = 16
)
$ErrorActionPreference = 'Stop'
Push-Location (Split-Path $PSScriptRoot -Parent)
try {
    $root = 'local/v20/validation-' + (Get-Date -Format 'yyyyMMdd-HHmmss-fff')
    New-Item -ItemType Directory -Path $root | Out-Null
    $model = 'artifacts/v13_candidate.pt'
    $rssm = 'artifacts/v17_rssm.pt'
    $status = [ordered]@{}
    function Invoke-Stage {
        param([string]$Name, [string[]]$Arguments, [switch]$AllowGateFailure)
        Write-Host "=== $Name ==="
        & $Python @Arguments
        $code = $LASTEXITCODE
        $status[$Name] = $code
        $status | ConvertTo-Json | Set-Content -Encoding utf8 "$root/stages.json"
        if ($code -ne 0 -and -not ($AllowGateFailure -and $code -eq 2)) { throw "$Name failed ($code). See $root/stages.json" }
    }
    Invoke-Stage -Name dependencies -Arguments @('-c','import torch,mujoco,langgraph,fastapi,pytest,httpx; print(torch.__version__, mujoco.__version__)')
    Invoke-Stage -Name tests -Arguments @('-m','pytest','-q','tests','worldmind/studio/tests','worldmind/chroma/tests','-o','junit_family=xunit2',"--junitxml=$root/tests.xml")
    Invoke-Stage -Name v14 -Arguments @('-m','worldmind.multi','verify','--model',$model,'--seed','450000','--out',"$root/v14.json") -AllowGateFailure
    Invoke-Stage -Name v15 -Arguments @('-m','worldmind.hierarchy','verify','--model',$model,'--seed','460000','--out',"$root/v15.json") -AllowGateFailure
    Invoke-Stage -Name train_collection -Arguments @('-m','worldmind.v2','collect','--model',$model,'--role','train','--seed','500000','--episodes',"$TrainEpisodes",'--out',"$root/train.json")
    Invoke-Stage -Name validation_collection -Arguments @('-m','worldmind.v2','collect','--model',$model,'--role','val','--seed','600000','--episodes',"$ValidationEpisodes",'--out',"$root/val.json")
    Invoke-Stage -Name fit -Arguments @('-m','worldmind.v2','fit','--train',"$root/train.json",'--val',"$root/val.json",'--out',"$root/candidate")
    Invoke-Stage -Name holdout_collection -Arguments @('-m','worldmind.v2','collect','--model',$model,'--role','holdout','--seed','700000','--episodes',"$HoldoutEpisodes",'--out',"$root/holdout.json")
    Invoke-Stage -Name shadow_evaluation -Arguments @('-m','worldmind.v2','evaluate','--train',"$root/train.json",'--val',"$root/val.json",'--holdout',"$root/holdout.json",'--candidate',"$root/candidate",'--rssm-path',$rssm,'--out',"$root/shadow.json")
    Invoke-Stage -Name v20 -Arguments @('-m','worldmind.v2','verify','--model',$model,'--skill-path',"$root/candidate/skills.json",'--seed','800000','--episodes',"$Episodes",'--out',"$root/v20.json") -AllowGateFailure
    $shadow = Get-Content "$root/shadow.json" -Raw | ConvertFrom-Json
    $ok = ($status.v14 -eq 0 -and $status.v15 -eq 0 -and $status.v20 -eq 0 -and $shadow.persistence_nonregression)
    [ordered]@{all_gates_passed=$ok; deployment_authorized=$false; rssm_control_authorized=$false; graph_control_authorized=$false; stages=$status} | ConvertTo-Json -Depth 5 | Set-Content -Encoding utf8 "$root/summary.json"
    Write-Host "Reports: $root; all_gates_passed=$ok"
    if (-not $ok) { exit 2 }
} finally { Pop-Location }
