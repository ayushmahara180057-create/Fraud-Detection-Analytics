# Run read-only DAX queries against the report open in Power BI Desktop (its local Analysis Services engine).
# Usage: powershell -File scripts/powerbi/run_dax.ps1 -Queries <queries.json> -OutDir <folder>
# queries.json: {"name": "EVALUATE ...", ...}; writes <OutDir>\<name>.csv (invariant culture), or <name>.csv.error.txt
param([Parameter(Mandatory)][string]$Queries, [Parameter(Mandatory)][string]$OutDir)
$ErrorActionPreference = 'Stop'
$inv = [Globalization.CultureInfo]::InvariantCulture

# One engine (msmdsrv.exe) runs per open Power BI file. With several open there is no reliable way to tell which one is
# the project (Power BI opened from the Start menu has no file on its command line), so refuse instead of guessing.
$engines = @(Get-CimInstance Win32_Process -Filter "Name = 'msmdsrv.exe'")
if ($engines.Count -eq 0) { throw "Power BI Desktop's engine (msmdsrv.exe) is not running - open dashboard/fraud_dashboard.pbip" }
if ($engines.Count -gt 1) { throw "$($engines.Count) Power BI files are open - leave only dashboard/fraud_dashboard.pbip open, so the checks query the right model" }
$proc = $engines[0]
$window = (Get-Process -Id $proc.ParentProcessId -ErrorAction SilentlyContinue).MainWindowTitle
"Power BI window: $window"
$dataDir = [regex]::Match($proc.CommandLine, '-s "([^"]+)"').Groups[1].Value
$port = (Get-Content (Join-Path $dataDir 'msmdsrv.port.txt') -Encoding Unicode).Trim()
$pbiBin = Split-Path ($proc.CommandLine -replace '^"([^"]+)".*$', '$1')
$asm = [Reflection.Assembly]::LoadFrom((Join-Path $pbiBin 'Microsoft.PowerBI.AdomdClient.dll'))
$ct = $asm.GetType('Microsoft.AnalysisServices.AdomdClient.AdomdConnection')
$conn = [Activator]::CreateInstance($ct, @("Data Source=localhost:$port"))
$conn.Open()
New-Item -ItemType Directory -Force $OutDir | Out-Null
$qs = Get-Content -Raw -Encoding UTF8 $Queries | ConvertFrom-Json
foreach ($p in $qs.PSObject.Properties) {
    $cmd = $conn.CreateCommand()
    $cmd.CommandText = $p.Value
    $out = Join-Path $OutDir ($p.Name + '.csv')
    try {
        $r = $cmd.ExecuteReader()
        $sb = New-Object Text.StringBuilder
        $names = for ($i = 0; $i -lt $r.FieldCount; $i++) { '"' + ($r.GetName($i) -replace '"', '""') + '"' }
        [void]$sb.AppendLine(($names -join ','))
        while ($r.Read()) {
            $cells = for ($i = 0; $i -lt $r.FieldCount; $i++) {
                $v = $r.GetValue($i)
                if ($v -is [DBNull] -or $null -eq $v) { '' }
                elseif ($v -is [double] -or $v -is [single]) { $v.ToString('R', $inv) }
                elseif ($v -is [decimal]) { $v.ToString($inv) }
                elseif ($v -is [string]) { '"' + ($v -replace '"', '""') + '"' }
                else { [Convert]::ToString($v, $inv) }
            }
            [void]$sb.AppendLine(($cells -join ','))
        }
        $r.Close()
        [IO.File]::WriteAllText($out, $sb.ToString(), (New-Object Text.UTF8Encoding $false))
        "ok    $($p.Name)"
    } catch {
        $msg = $_.Exception.Message; $e = $_.Exception
        while ($e.InnerException) { $e = $e.InnerException; $msg = $e.Message }
        [IO.File]::WriteAllText($out + '.error.txt', $msg)
        "ERROR $($p.Name): $msg"
    }
}
$conn.Close()
