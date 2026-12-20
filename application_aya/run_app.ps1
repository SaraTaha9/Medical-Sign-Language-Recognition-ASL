# Lance l'application locale ASL Medical Translator puis ouvre le navigateur.
Set-Location $PSScriptRoot
Start-Process "http://127.0.0.1:8000"
& "D:\conda_envs\asl-med\python.exe" -m uvicorn webapp.server:app --host 127.0.0.1 --port 8000
