<# Register a password-free, per-user RSS task. Plan/Status do not install tasks.
   No shell is launched by the task: pythonw runs the bounded worker directly. #>
[CmdletBinding()]
param(
    [ValidateSet('Plan','Install','Status','Disable')][string]$Mode='Status',
    [string]$Store,
    [string]$Python
)
$ErrorActionPreference='Stop'
$repoRoot=[IO.Path]::GetFullPath((Split-Path -Parent $PSScriptRoot))
if (-not $Store) { $Store=Join-Path $repoRoot '.digalpha' }
$storePath=[IO.Path]::GetFullPath($Store).TrimEnd('\')
if (-not $Python) { $Python=(Get-Command python.exe -CommandType Application | Select-Object -First 1).Source }
$pythonPath=[IO.Path]::GetFullPath($Python)
$pythonwPath=Join-Path (Split-Path -Parent $pythonPath) 'pythonw.exe'
foreach ($value in @($storePath,$repoRoot,$pythonwPath)) {
    if ($value -match '[\x00-\x1f"]') { throw 'Paths cannot contain control characters or quotes.' }
}
if (-not (Test-Path -LiteralPath $pythonwPath -PathType Leaf)) { throw 'Existing pythonw.exe is required; no runtime is installed automatically.' }
if (-not (Test-Path -LiteralPath (Join-Path $repoRoot 'digalpha\poll_worker.py') -PathType Leaf)) { throw 'Worker is missing from this checkout.' }
$taskHash=[Security.Cryptography.SHA256]::Create()
try { $identityHash=([BitConverter]::ToString($taskHash.ComputeHash([Text.Encoding]::UTF8.GetBytes($storePath.ToLowerInvariant())))).Replace('-','').ToLowerInvariant() }
finally { $taskHash.Dispose() }
$taskName='digAlpha-ResearchPoll-'+$identityHash.Substring(0,10)
$userSid=[Security.Principal.WindowsIdentity]::GetCurrent().User.Value
$description='digAlpha RSS collector v1; store='+$storePath
$arguments='-B -m digalpha.poll_worker --store "'+$storePath+'"'
function XmlText([string]$value) { [Security.SecurityElement]::Escape($value) }
$start=(Get-Date).AddMinutes(30).ToString('yyyy-MM-ddTHH:mm:ssK')
$taskXml=@"
<?xml version="1.0" encoding="UTF-16"?>
<Task version="1.2" xmlns="http://schemas.microsoft.com/windows/2004/02/mit/task">
  <RegistrationInfo><Description>$(XmlText $description)</Description></RegistrationInfo>
  <Triggers><TimeTrigger><Repetition><Interval>PT30M</Interval><StopAtDurationEnd>false</StopAtDurationEnd></Repetition><StartBoundary>$start</StartBoundary><Enabled>true</Enabled></TimeTrigger></Triggers>
  <Principals><Principal id="Author"><UserId>$userSid</UserId><LogonType>InteractiveToken</LogonType><RunLevel>LeastPrivilege</RunLevel></Principal></Principals>
  <Settings><MultipleInstancesPolicy>IgnoreNew</MultipleInstancesPolicy><DisallowStartIfOnBatteries>false</DisallowStartIfOnBatteries><StopIfGoingOnBatteries>false</StopIfGoingOnBatteries><AllowHardTerminate>true</AllowHardTerminate><StartWhenAvailable>true</StartWhenAvailable><RunOnlyIfNetworkAvailable>true</RunOnlyIfNetworkAvailable><AllowStartOnDemand>true</AllowStartOnDemand><Enabled>true</Enabled><Hidden>true</Hidden><WakeToRun>false</WakeToRun><ExecutionTimeLimit>PT5M</ExecutionTimeLimit><Priority>7</Priority></Settings>
  <Actions Context="Author"><Exec><Command>$(XmlText $pythonwPath)</Command><Arguments>$(XmlText $arguments)</Arguments><WorkingDirectory>$(XmlText $repoRoot)</WorkingDirectory></Exec></Actions>
</Task>
"@
if ($Mode -eq 'Plan') {
    [ordered]@{task_name=$taskName;interval_minutes=30;store=$storePath;pythonw=$pythonwPath;xml=$taskXml;mutations=0} | ConvertTo-Json -Depth 4
    exit 0
}
function ReadCollectorTask {
    try { Get-ScheduledTask -TaskName $taskName -TaskPath '\' -ErrorAction Stop }
    catch {
        if ($_.FullyQualifiedErrorId -like 'CmdletizationQuery_NotFound*') { return $null }
        throw
    }
}
$task=ReadCollectorTask
if ($task) {
    $principalSid=$task.Principal.UserId
    if ($principalSid -notlike 'S-1-*') {
        $principalSid=([Security.Principal.NTAccount]::new($principalSid)).Translate([Security.Principal.SecurityIdentifier]).Value
    }
    if ($task.Description -ne $description -or @($task.Actions).Count -ne 1 -or
        $task.Actions[0].Execute -ne $pythonwPath -or $task.Actions[0].Arguments -ne $arguments -or
        $task.Actions[0].WorkingDirectory -ne $repoRoot -or $principalSid -ne $userSid) {
        throw 'Existing task identity differs; refusing to change an unrelated task.'
    }
}
if ($Mode -eq 'Install') {
    if (-not $task) {
        $task=Register-ScheduledTask -TaskName $taskName -TaskPath '\' -Xml $taskXml
    } elseif ($task.State -eq 'Disabled') {
        throw 'This task is disabled. Enable it explicitly in Task Scheduler after reviewing the configuration.'
    }
}
if ($Mode -eq 'Disable') {
    if (-not $task) { throw 'No matching task is installed.' }
    Disable-ScheduledTask -TaskName $taskName -TaskPath '\' | Out-Null
}
$task=ReadCollectorTask
if (-not $task) {
    [ordered]@{task_name=$taskName;installed=$false;store=$storePath} | ConvertTo-Json
    exit 0
}
$info=Get-ScheduledTaskInfo -TaskName $taskName -TaskPath '\'
[xml]$actual=Export-ScheduledTask -TaskName $taskName -TaskPath '\'
$settings=$actual.Task.Settings
$valid=($actual.Task.Triggers.TimeTrigger.Repetition.Interval -eq 'PT30M' -and
    $settings.MultipleInstancesPolicy -eq 'IgnoreNew' -and $settings.StartWhenAvailable -eq 'true' -and
    -not $task.Settings.WakeToRun -and $settings.RunOnlyIfNetworkAvailable -eq 'true' -and
    $settings.Hidden -eq 'true' -and $settings.ExecutionTimeLimit -eq 'PT5M' -and
    [string]$task.Principal.LogonType -eq 'Interactive' -and [string]$task.Principal.RunLevel -eq 'Limited')
[ordered]@{task_name=$taskName;installed=$true;configuration_valid=$valid;state=[string]$task.State;
    interval_minutes=30;store=$storePath;pythonw=$pythonwPath;last_result=$info.LastTaskResult;
    last_run_utc=$info.LastRunTime.ToUniversalTime().ToString('o');next_run_utc=$info.NextRunTime.ToUniversalTime().ToString('o');
    requires_logged_in_user=$true;wakes_computer=$false;growing_log_file=$false} | ConvertTo-Json -Depth 4
if (-not $valid) { throw 'Registered schedule does not match the 30-minute bounded worker configuration.' }
