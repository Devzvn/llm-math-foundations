#Requires -Version 5.1
param(
  [int]$Port = 4321
)

$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

$PidFile = Join-Path $Root '.dev-server.pid'
$LogFile = Join-Path $Root '.dev-server.log'
$ErrFile = Join-Path $Root '.dev-server.err.log'
$Url = "http://127.0.0.1:$Port/"

function Test-ProcessAlive([int]$ProcessId) {
  try {
    Get-Process -Id $ProcessId -ErrorAction Stop | Out-Null
    return $true
  } catch {
    return $false
  }
}

function Get-SavedPid {
  if (-not (Test-Path $PidFile)) {
    return $null
  }
  $raw = (Get-Content -Path $PidFile -Raw).Trim()
  $parsed = 0
  if ([int]::TryParse($raw, [ref]$parsed) -and $parsed -gt 0) {
    return $parsed
  }
  return $null
}

function Test-PortListening([int]$ListenPort) {
  $conn = Get-NetTCPConnection -LocalPort $ListenPort -State Listen -ErrorAction SilentlyContinue
  return [bool]$conn
}

function Show-LogTail {
  foreach ($file in @($LogFile, $ErrFile)) {
    if (Test-Path $file) {
      Write-Host "---- $(Split-Path $file -Leaf) ----"
      Get-Content -Path $file -Tail 40 | ForEach-Object { Write-Host $_ }
    }
  }
}

$savedPid = Get-SavedPid
if ($savedPid -and (Test-ProcessAlive $savedPid)) {
  Write-Host "开发服务器已在运行，PID $savedPid"
  Write-Host $Url
  Start-Process $Url
  exit 0
}

if ($savedPid) {
  Remove-Item -Path $PidFile -Force -ErrorAction SilentlyContinue
}

$nodeCmd = Get-Command node -ErrorAction SilentlyContinue
if (-not $nodeCmd) {
  throw '未找到 Node.js。需要 22.12 或更高版本。'
}

$nodeVersionText = (& node -v).Trim().TrimStart('v')
$nodeVersion = [version]$nodeVersionText
if ($nodeVersion -lt [version]'22.12.0') {
  throw "当前 Node.js 是 $nodeVersionText，需要 22.12 或更高版本。"
}

$npmCmd = Get-Command npm.cmd -ErrorAction SilentlyContinue
if (-not $npmCmd) {
  throw '未找到 npm.cmd。'
}

if (-not (Test-Path (Join-Path $Root 'node_modules'))) {
  Write-Host '未找到 node_modules，正在执行 npm install ...'
  & $npmCmd.Source install
  if ($LASTEXITCODE -ne 0) {
    throw "npm install 失败，退出码 $LASTEXITCODE。"
  }
}

if (Test-PortListening $Port) {
  throw "端口 $Port 已被占用。先运行 stop.cmd，或换一个端口：.\start.ps1 -Port 4322"
}

foreach ($file in @($LogFile, $ErrFile)) {
  if (Test-Path $file) {
    Remove-Item -Path $file -Force
  }
}

$npmArgs = @(
  'run', 'dev', '--',
  '--port', "$Port",
  '--host', '127.0.0.1',
  '--strictPort'
)

$proc = Start-Process -FilePath $npmCmd.Source `
  -ArgumentList $npmArgs `
  -WorkingDirectory $Root `
  -RedirectStandardOutput $LogFile `
  -RedirectStandardError $ErrFile `
  -PassThru `
  -WindowStyle Hidden

Set-Content -Path $PidFile -Value $proc.Id -Encoding ASCII

$deadline = (Get-Date).AddSeconds(90)
$ready = $false
while ((Get-Date) -lt $deadline) {
  if ($proc.HasExited) {
    Remove-Item -Path $PidFile -Force -ErrorAction SilentlyContinue
    Show-LogTail
    throw "开发服务器启动失败，退出码 $($proc.ExitCode)。"
  }
  if (Test-PortListening $Port) {
    $ready = $true
    break
  }
  Start-Sleep -Milliseconds 400
}

if (-not $ready) {
  Show-LogTail
  throw "等待开发服务器超时。日志在 .dev-server.log 和 .dev-server.err.log。"
}

Write-Host "开发服务器已启动，PID $($proc.Id)"
Write-Host $Url
Start-Process $Url
