param([int]$Workers = 2, [string]$Only = "")
for ($i = 0; $i -lt $Workers; $i++) {
    $line = "cmd /c F:\moral_pilot\trackc\.venv\Scripts\python.exe -u -m tracka.grid --worker $i --only `"$Only`" >> F:\moral_pilot\tracka\logs\grid_$i.log 2>&1"
    Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine=$line; CurrentDirectory='F:\moral_pilot\tracka\code'} | Select-Object ProcessId,ReturnValue
    Start-Sleep -Seconds 5
}
