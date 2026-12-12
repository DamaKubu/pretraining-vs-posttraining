param([string]$Name, [string]$Cmd)
$line = "cmd /c F:\moral_pilot\trackc\.venv\Scripts\python.exe -u -m $Cmd > F:\moral_pilot\tracka\logs\$Name.log 2>&1"
Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine=$line; CurrentDirectory='F:\moral_pilot\tracka\code'} | Select-Object ProcessId,ReturnValue
