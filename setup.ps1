# Smart Plant - installs everything needed to run the project (Windows).
# Usage: powershell -ExecutionPolicy Bypass -File .\setup.ps1

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

function Test-Command($name) {
    return [bool](Get-Command $name -ErrorAction SilentlyContinue)
}

function Assert-Ok($step) {
    if ($LASTEXITCODE -ne 0) { throw "Failed: $step" }
}

function Update-Path {
    $env:Path = [Environment]::GetEnvironmentVariable("Path", "Machine") + ";" +
                [Environment]::GetEnvironmentVariable("Path", "User")
}

function Install-WithWinget($id) {
    if (-not (Test-Command winget)) {
        throw "winget not found. Install 'App Installer' from the Microsoft Store."
    }
    winget install --id $id -e --accept-package-agreements --accept-source-agreements
    Assert-Ok "install $id"
    Update-Path
}

Write-Host "== 1/4 Python 3.12 ==" -ForegroundColor Green
$hasPython = $false
if (Test-Command py) {
    $hasPython = [bool](py -0p | Select-String "3\.12")
}
if (-not $hasPython) { Install-WithWinget "Python.Python.3.12" }

Write-Host "== 2/4 Virtual environment and Python packages ==" -ForegroundColor Green
if (-not (Test-Path ".venv")) {
    py -3.12 -m venv .venv
    Assert-Ok "create virtual environment"
}
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install --upgrade pip
Assert-Ok "upgrade pip"
& $python -m pip install -r requirements.txt
Assert-Ok "install Python packages"

Write-Host "== 3/4 Arduino CLI, ESP32 core and libraries ==" -ForegroundColor Green
if (-not (Test-Command arduino-cli)) { Install-WithWinget "ArduinoSA.CLI" }
if (-not (Test-Command arduino-cli)) {
    throw "arduino-cli is not on PATH yet. Open a new terminal and run this script again."
}
$espUrl = "https://espressif.github.io/arduino-esp32/package_esp32_index.json"
arduino-cli core update-index --additional-urls $espUrl
Assert-Ok "update board index"
arduino-cli core install esp32:esp32 --additional-urls $espUrl
Assert-Ok "install ESP32 core"
arduino-cli lib install "DHT sensor library" "OneWire" "DallasTemperature"
Assert-Ok "install Arduino libraries"

Write-Host "== 4/4 Configuration file ==" -ForegroundColor Green
if (-not (Test-Path ".env")) {
    Copy-Item ".env.example" ".env"
    Write-Host "Created .env - add your ThingsBoard token."
}

Write-Host "`nSetup complete." -ForegroundColor Green
Write-Host "Simulator : .\.venv\Scripts\python.exe `"Cloud (Simulated)\main.py`""
Write-Host "Training  : .\.venv\Scripts\python.exe `"Machine Learning\lstm_multihorizon_predictor.py`""
Write-Host "Compile   : arduino-cli compile --fqbn esp32:esp32:esp32doit-devkit-v1 Esp32_Codes\Thingsboard_Telemetry"
Write-Host "Upload    : arduino-cli upload -p COM3 --fqbn esp32:esp32:esp32doit-devkit-v1 Esp32_Codes\Thingsboard_Telemetry"
