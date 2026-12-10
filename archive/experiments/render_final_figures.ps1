param(
    [string]$FigureDirectory = "runs/final_realtime_split_dqn/figures"
)
$ErrorActionPreference = "Stop"
$edge = Join-Path ${env:ProgramFiles(x86)} "Microsoft\Edge\Application\msedge.exe"
if (-not (Test-Path -LiteralPath $edge)) { throw "Microsoft Edge was not found at $edge" }
$directory = (Resolve-Path -LiteralPath $FigureDirectory).Path
Get-ChildItem -LiteralPath $directory -Filter "*.svg" | ForEach-Object {
    $base = [System.IO.Path]::GetFileNameWithoutExtension($_.Name)
    $uri = ([System.Uri]$_.FullName).AbsoluteUri
    $png = Join-Path $directory ($base + ".png")
    $pdf = Join-Path $directory ($base + ".pdf")
    & $edge --headless --disable-gpu --no-first-run --hide-scrollbars --window-size=1600,1000 "--screenshot=$png" $uri | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "Edge PNG export failed for $base" }
    & $edge --headless --disable-gpu --no-first-run --no-pdf-header-footer "--print-to-pdf=$pdf" $uri | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "Edge PDF export failed for $base" }
}
