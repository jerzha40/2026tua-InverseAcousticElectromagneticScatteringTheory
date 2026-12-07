# Windows 11 / PowerShell. Build a self-contained PySide6 + NumPy/SciPy one-file EXE.
# Run from this directory: powershell -ExecutionPolicy Bypass -File .\build_windows.ps1
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
$python = '.\.venv\Scripts\python.exe'
if (!(Test-Path $python)) {
    try { py -3.11 -m venv .venv }
    catch { python -m venv .venv }
}
& $python -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) { throw 'pip upgrade failed' }
& $python -m pip install -r requirements.txt 'pytest>=8,<10'
if ($LASTEXITCODE -ne 0) { throw 'dependency installation failed' }
& $python -m pytest -q
if ($LASTEXITCODE -ne 0) { throw 'core tests failed' }
& $python -m PyInstaller --noconfirm --clean --onefile --windowed `
    --name ScatteringLab --paths . --distpath '.\dist\onefile\ScatteringLab' `
    --workpath '.\build\onefile' `
    --collect-all scipy --collect-data matplotlib --collect-all shapely `
    scattering_lab\__main__.py
if ($LASTEXITCODE -ne 0) { throw 'PyInstaller failed' }
# Prove the EXE is independent by running it alone in a temporary directory.
$exe = Join-Path $PSScriptRoot 'dist\onefile\ScatteringLab\ScatteringLab.exe'
$check = Join-Path (Join-Path $PSScriptRoot 'build') ('ScatteringLab-check-' + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $check | Out-Null
try {
    $standalone = Join-Path $check 'ScatteringLab.exe'
    Copy-Item $exe $standalone
    $p = Start-Process -FilePath $standalone -WorkingDirectory $check -ArgumentList '--self-test' -Wait -PassThru
    if ($p.ExitCode -ne 0) { throw ('Packaged EXE self-test failed: ' + $p.ExitCode) }
    $guiTest = Start-Process -FilePath $standalone -WorkingDirectory $check -ArgumentList '--gui-self-test' -Wait -PassThru
    if ($guiTest.ExitCode -ne 0) { throw ('Packaged EXE Qt GUI self-test failed: ' + $guiTest.ExitCode) }
} finally {
    Remove-Item -LiteralPath $check -Recurse -Force
}
& $python examples\create_points.py
if ($LASTEXITCODE -ne 0) { throw 'sample point data creation failed' }
New-Item -ItemType Directory -Force -Path '.\dist\onefile\ScatteringLab\examples' | Out-Null
Copy-Item '.\examples\obstacle.py' '.\dist\onefile\ScatteringLab\examples\obstacle.py' -Force
Copy-Item '.\examples\sample_points.mat' '.\dist\onefile\ScatteringLab\examples\sample_points.mat' -Force
Copy-Item '.\examples\sample_points.csv' '.\dist\onefile\ScatteringLab\examples\sample_points.csv' -Force
# The teacher's submission requires *source code* as well as a runnable app.
$src = '.\dist\onefile\ScatteringLab\source'
New-Item -ItemType Directory -Force -Path $src | Out-Null
Copy-Item '.\scattering_lab' (Join-Path $src 'scattering_lab') -Recurse -Force
Copy-Item '.\tests' (Join-Path $src 'tests') -Recurse -Force
Copy-Item '.\examples' (Join-Path $src 'examples') -Recurse -Force
Copy-Item '.\requirements.txt', '.\requirements-core.txt' -Destination $src -Force
# Remove generated cache files from the packaged source snapshot.
Get-ChildItem -Path $src -Directory -Recurse | Where-Object { $_.Name -in @('__pycache__','.pytest_cache') } | Remove-Item -Recurse -Force
Get-ChildItem -Path $src -Recurse -File -Filter '*.pyc' | Remove-Item -Force
Write-Host ''
Write-Host 'BUILD FINISHED: dist\onefile\ScatteringLab\ScatteringLab.exe' -ForegroundColor Green
Write-Host 'The EXE runs independently; distribute it together with examples and source for submission.'
