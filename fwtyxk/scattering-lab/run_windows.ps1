# Run the app from Python source; no MATLAB required.
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
$python = '.\.venv\Scripts\python.exe'
if (!(Test-Path $python)) {
    try { py -3.11 -m venv .venv }
    catch { python -m venv .venv }
}
& $python -m pip install -r requirements.txt
if ($LASTEXITCODE -ne 0) { throw 'Unable to install requirements' }
& $python -m scattering_lab
