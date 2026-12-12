param([string]$Pattern = "*-m tracka.*")
Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -like $Pattern } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue; $_.ProcessId }
