#Requires -Version 5.1
$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

$PidFile = Join-Path $Root '.dev-server.pid'

function Test-ProcessAlive([int]$ProcessId) {
  try {
    Get-Process -Id $ProcessId -ErrorAction Stop | Out-Null
    return $true
  } catch {
    return $false
  }
}

if (-not (Test-Path $PidFile)) {
  Write-Host '没有正在运行的开发服务器。'
  exit 0
}

$raw = (Get-Content -Path $PidFile -Raw).Trim()
$savedPid = 0
if (-not [int]::TryParse($raw, [ref]$savedPid) -or $savedPid -le 0) {
  Remove-Item -Path $PidFile -Force -ErrorAction SilentlyContinue
  Write-Host '没有正在运行的开发服务器。'
  exit 0
}

if (-not (Test-ProcessAlive $savedPid)) {
  Remove-Item -Path $PidFile -Force -ErrorAction SilentlyContinue
  Write-Host '开发服务器已经停止。'
  exit 0
}

& taskkill.exe /PID $savedPid /T /F | Out-Null
$deadline = (Get-Date).AddSeconds(10)
while ((Get-Date) -lt $deadline -and (Test-ProcessAlive $savedPid)) {
  Start-Sleep -Milliseconds 200
}

Remove-Item -Path $PidFile -Force -ErrorAction SilentlyContinue

if (Test-ProcessAlive $savedPid) {
  throw "未能停止开发服务器，PID $savedPid。"
}

Write-Host "开发服务器已停止，PID $savedPid"
