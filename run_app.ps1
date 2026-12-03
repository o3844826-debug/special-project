$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot

$python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $python)) {
    throw "Sanal ortam bulunamadi. README.md dosyasindaki kurulum adimlarini uygula."
}

& $python -m streamlit run (Join-Path $PSScriptRoot "app.py")
