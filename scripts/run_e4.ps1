param(
    [string]$Exe = "build\release\traffic_sign.exe",
    [string]$InputVideo = "data/normalized/traffic_03.mp4",
    [string]$OutRoot = "results/class_id/e4_roi_schedule",
    [int]$Repeats = 3
)

$ErrorActionPreference = "Stop"

if (-not (Test-Path $Exe)) {
    throw "Khong tim thay $Exe. Hay build Release truoc khi chay E4."
}
if (-not (Test-Path $InputVideo)) {
    throw "Khong tim thay video dau vao: $InputVideo"
}

$configs = @(
    @{ Cores = 1; Workers = 1 },
    @{ Cores = 2; Workers = 2 },
    @{ Cores = 4; Workers = 4 },
    @{ Cores = 6; Workers = 6 },
    @{ Cores = 6; Workers = 8 },
    @{ Cores = 6; Workers = 10 },
    @{ Cores = 6; Workers = 12 }
)
$schedules = @("static", "dynamic", "guided")

New-Item -ItemType Directory -Force -Path $OutRoot | Out-Null
$summaryLog = Join-Path $OutRoot "e4_results.txt"
"" | Set-Content -Path $summaryLog -Encoding UTF8

foreach ($sched in $schedules) {
    foreach ($cfg in $configs) {
        for ($r = 1; $r -le $Repeats; $r++) {
            $tag = "e4_${sched}_c$($cfg.Cores)_w$($cfg.Workers)_r$r"
            $runDir = Join-Path $OutRoot $tag
            New-Item -ItemType Directory -Force -Path $runDir | Out-Null
            $outVideo = Join-Path $runDir "result.mp4"
            $outCsv = Join-Path $runDir "timings.csv"
            $outCls = Join-Path $runDir "classes.csv"
            $outLog = Join-Path $runDir "run.log"

            Write-Host "Running $tag ..."
            $args = @(
                "--input", $InputVideo,
                "--output", $outVideo,
                "--mode", "intra-frame",
                "--tsc-class-id-only",
                "--cores", $cfg.Cores,
                "--threads", $cfg.Workers,
                "--schedule", $sched,
                "--csv", $outCsv,
                "--classifications", $outCls
            )
            & $Exe @args 2>&1 | Tee-Object -FilePath $outLog
            if ($LASTEXITCODE -ne 0) {
                throw "That bai khi chay $tag (exit code $LASTEXITCODE)"
            }

            Add-Content -Path $summaryLog -Value "========== $tag ==========" -Encoding UTF8
            Get-Content -Path $outLog -Encoding UTF8 | Add-Content -Path $summaryLog -Encoding UTF8
        }
    }
}

Write-Host "Hoan tat E4. Log tong hop: $summaryLog"

