# Usage: powershell -ExecutionPolicy Bypass -File .\make_submission_windows.ps1 -StudentLabel '姓名+学号+BIE'
param([Parameter(Mandatory=$true)][string]$StudentLabel)
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
$target = Join-Path $PSScriptRoot 'dist\onefile\ScatteringLab'
if (!(Test-Path (Join-Path $target 'ScatteringLab.exe'))) {
    throw 'Build first: run build_windows.ps1'
}
$name = $StudentLabel.Trim()
if ([string]::IsNullOrWhiteSpace($name)) { throw 'A nonempty submission label is required' }
$rarExe = @('C:\Program Files\WinRAR\Rar.exe','C:\Program Files (x86)\WinRAR\Rar.exe') | Where-Object { Test-Path $_ } | Select-Object -First 1
if (!$rarExe) {
    $rarCmd = Get-Command rar.exe -ErrorAction SilentlyContinue
    if ($rarCmd) { $rarExe = $rarCmd.Source }
}
if (!$rarExe) {
    Write-Warning 'WinRAR Rar.exe not found. Cannot create genuine RAR with built-in PowerShell.'
    Write-Host 'Install WinRAR or create a RAR from the entire dist\onefile\ScatteringLab folder manually.'
    exit 2
}
$out = Join-Path $PSScriptRoot ($name + '.rar')
if (Test-Path $out) { Remove-Item $out -Force }
Push-Location '.\dist\onefile'
try {
    & $rarExe a -r $out 'ScatteringLab'
    if ($LASTEXITCODE -ne 0) { throw 'RAR compression failed' }
} finally { Pop-Location }
Write-Host "Submission created: $out" -ForegroundColor Green
