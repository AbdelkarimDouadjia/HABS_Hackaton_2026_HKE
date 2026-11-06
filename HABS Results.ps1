param(
    [ValidateSet('status', 'ls', 'logs', 'get', 'watch')]
    [string]$Action = 'status',
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$JobArguments
)

$ErrorActionPreference = 'Stop'
$credentialPath = Join-Path $env:LOCALAPPDATA 'HABS-Hackathon\team-results.dpapi'
$secret = Get-Content -LiteralPath $credentialPath | ConvertTo-SecureString
$previousSas = $env:HABS_SAS
try {
    $env:HABS_SAS = [System.Net.NetworkCredential]::new('', $secret).Password
    & "$PSScriptRoot\.venv\Scripts\habs.exe" $Action @JobArguments
    $resultCode = $LASTEXITCODE
}
finally {
    $env:HABS_SAS = $previousSas
    $secret.Dispose()
}
exit $resultCode
