# Windows 11 / PowerShell. Build a portable PySide6 + NumPy/SciPy EXE folder.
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
& $python -m PyInstaller --noconfirm --clean --onedir --windowed `
    --name ScatteringLab --paths . `
    --collect-all scipy --collect-data matplotlib --collect-all shapely `
    scattering_lab\__main__.py
if ($LASTEXITCODE -ne 0) { throw 'PyInstaller failed' }
# Test the frozen executable (including NumPy/SciPy native binaries) without opening Qt.
$exe = Join-Path $PSScriptRoot 'dist\ScatteringLab\ScatteringLab.exe'
$p = Start-Process -FilePath $exe -ArgumentList '--self-test' -Wait -PassThru
if ($p.ExitCode -ne 0) { throw ('Packaged EXE self-test failed: ' + $p.ExitCode) }
$guiTest = Start-Process -FilePath $exe -ArgumentList '--gui-self-test' -Wait -PassThru
if ($guiTest.ExitCode -ne 0) { throw ('Packaged EXE Qt GUI self-test failed: ' + $guiTest.ExitCode) }
& $python examples\create_points.py
if ($LASTEXITCODE -ne 0) { throw 'sample point data creation failed' }
New-Item -ItemType Directory -Force -Path '.\dist\ScatteringLab\examples' | Out-Null
Copy-Item '.\examples\obstacle.py' '.\dist\ScatteringLab\examples\obstacle.py' -Force
Copy-Item '.\examples\sample_points.mat' '.\dist\ScatteringLab\examples\sample_points.mat' -Force
Copy-Item '.\examples\sample_points.csv' '.\dist\ScatteringLab\examples\sample_points.csv' -Force
Copy-Item '.\README.md' '.\dist\ScatteringLab\README.md' -Force
Copy-Item '.\COURSE_GUIDE.md' '.\dist\ScatteringLab\COURSE_GUIDE.md' -Force
# The teacher's submission requires *source code* as well as a runnable app.
$src = '.\dist\ScatteringLab\source'
New-Item -ItemType Directory -Force -Path $src | Out-Null
Copy-Item '.\scattering_lab' (Join-Path $src 'scattering_lab') -Recurse -Force
Copy-Item '.\tests' (Join-Path $src 'tests') -Recurse -Force
Copy-Item '.\examples' (Join-Path $src 'examples') -Recurse -Force
Copy-Item '.\requirements.txt', '.\README.md', '.\COURSE_GUIDE.md', '.\TEACHING_NOTES.md' -Destination $src -Force
# Remove generated cache files from the packaged source snapshot.
Get-ChildItem -Path $src -Directory -Recurse | Where-Object { $_.Name -in @('__pycache__','.pytest_cache') } | Remove-Item -Recurse -Force
Get-ChildItem -Path $src -Recurse -File -Filter '*.pyc' | Remove-Item -Force
Write-Host ''
Write-Host 'BUILD FINISHED: dist\ScatteringLab\ScatteringLab.exe' -ForegroundColor Green
Write-Host 'Test the EXE on this Windows PC, then distribute the ENTIRE ScatteringLab folder.'
