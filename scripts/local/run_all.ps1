<#
.SYNOPSIS
    Builds the project (Release, MSVC + CUDA + Ninja) and runs every test
    executable (every kernel version and every pipeline version) on the local
    NVIDIA GPU, then prints a summary table and saves it as CSV.

.EXAMPLE
    .\scripts\local\run_all.ps1                 # build + run everything 3 times
    .\scripts\local\run_all.ps1 -Runs 10        # 10 runs per test (more stable averages)
    .\scripts\local\run_all.ps1 -SkipBuild      # only run (uses the existing bin\*.exe)
    .\scripts\local\run_all.ps1 -Filter attention   # only tests whose exe name matches
    .\scripts\local\run_all.ps1 -h              # show this help message

.NOTES
    Windows only. Needs: CUDA Toolkit, Visual Studio with "Desktop development with C++".
    If PowerShell refuses to run scripts, run once:
        Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
#>
param(
    [int]$Runs = 3,
    [switch]$SkipBuild,
    [string]$Filter = "",
    [Alias("h")]
    [switch]$Help
)

if ($Help) {
    Get-Help $MyInvocation.MyCommand.Path -Detailed
    exit 0
}

$ErrorActionPreference = "Stop"
$Root   = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$BinDir = Join-Path $Root "bin"
$BuildDir = Join-Path $Root "build"

# ---------------------------------------------------------------------------
# 1. Build
# ---------------------------------------------------------------------------
function Import-VsEnvironment {
    $vswhere = Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio\Installer\vswhere.exe"
    if (-not (Test-Path $vswhere)) { throw "Visual Studio not found (vswhere.exe missing)." }
    $vs = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    if (-not $vs) { throw "Visual Studio with C++ tools not found. Install 'Desktop development with C++'." }

    $vcvars = Join-Path $vs "VC\Auxiliary\Build\vcvars64.bat"
    # Run vcvars64 in cmd and copy the resulting environment into this PowerShell session.
    $envDump = & cmd.exe /c "`"$vcvars`" >nul 2>&1 && set"
    foreach ($line in $envDump) {
        $i = $line.IndexOf("=")
        if ($i -gt 0) { Set-Item -Path ("env:" + $line.Substring(0, $i)) -Value $line.Substring($i + 1) }
    }
    # Prefer the CMake and Ninja bundled with Visual Studio (they know this VS version).
    $cmakeDir = Join-Path $vs "Common7\IDE\CommonExtensions\Microsoft\CMake"
    $env:PATH = (Join-Path $cmakeDir "CMake\bin") + ";" + (Join-Path $cmakeDir "Ninja") + ";" + $env:PATH
    Write-Host "Visual Studio: $vs"
}

if (-not $SkipBuild) {
    Write-Host "=== Building (Release) ===" -ForegroundColor Cyan
    Import-VsEnvironment
    if (-not (Get-Command nvcc -ErrorAction SilentlyContinue)) { throw "nvcc not found: install the CUDA Toolkit." }

    if (-not (Test-Path (Join-Path $Root "third_party\googletest\CMakeLists.txt"))) {
        Write-Host "Fetching Google Test submodule..."
        git -C $Root submodule update --init
    }

    cmake -S $Root -B $BuildDir -G Ninja -DCMAKE_BUILD_TYPE=Release | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "CMake configure failed." }
    cmake --build $BuildDir
    if ($LASTEXITCODE -ne 0) { throw "Build failed." }
}

# ---------------------------------------------------------------------------
# 2. Run every *_test.exe $Runs times and parse its output
# ---------------------------------------------------------------------------
$exes = Get-ChildItem -Path $BinDir -Filter "*_test.exe" | Where-Object { $_.Name -like "*$Filter*" } | Sort-Object Name
if (-not $exes) { throw "No *_test.exe in $BinDir (build first, or check -Filter)." }

# key = "<exe>|<gtest name>" -> @{ Times = list; Failed = bool; Check = string }
$results = [ordered]@{}

foreach ($exe in $exes) {
    for ($r = 1; $r -le $Runs; $r++) {
        Write-Host ("=== {0}  (run {1}/{2}) ===" -f $exe.BaseName, $r, $Runs) -ForegroundColor Cyan
        # Windows PowerShell turns stderr lines of native programs into errors: don't stop on them.
        $ErrorActionPreference = "Continue"
        $output = & $exe.FullName 2>&1 | ForEach-Object { "$_" }
        $ErrorActionPreference = "Stop"
        $current = $null
        foreach ($line in $output) {
            if ($line -match '^\[ RUN\s+\] (\S+)') {
                $current = "$($exe.BaseName)|$($Matches[1])"
                if (-not $results.Contains($current)) {
                    $results[$current] = @{ Times = New-Object System.Collections.Generic.List[double]; Failed = $false; Check = "" }
                }
            }
            elseif ($current -and $line -match '(PASS|FAIL)\s+\(max abs diff = ([^ ]+)') {
                if ($Matches[1] -eq "FAIL") { $results[$current].Failed = $true }
                $results[$current].Check = "maxdiff " + $Matches[2]
            }
            # kernel tests:   "version 2: 0.1675 ms/launch (avg over 20)"
            # pipeline tests: "GPU (kernel v1, pipeline v6-cuda_graph): 3.4015 ms/forward pass"
            elseif ($current -and $line -match '([\d.]+) ms/(launch|forward pass)') {
                $results[$current].Times.Add([double]::Parse($Matches[1], [Globalization.CultureInfo]::InvariantCulture))
            }
            elseif ($current -and $line -match '^\[\s+FAILED\s+\] (\S+) \(') {
                $results[$current].Failed = $true
            }
        }
        if ($LASTEXITCODE -ne 0) { Write-Host "  exit code $LASTEXITCODE" -ForegroundColor Red }
    }
}

# ---------------------------------------------------------------------------
# 3. Summary
# ---------------------------------------------------------------------------
$rows = foreach ($key in $results.Keys) {
    $exeName, $testName = $key -split '\|', 2
    $t = $results[$key].Times
    $avg = $null; $min = $null; $std = $null
    if ($t.Count -gt 0) {
        $avg = ($t | Measure-Object -Average).Average
        $min = ($t | Measure-Object -Minimum).Minimum
        $sq = 0.0; foreach ($x in $t) { $sq += ($x - $avg) * ($x - $avg) }
        $std = [Math]::Sqrt($sq / $t.Count)
    }
    $status = "OK"
    if ($results[$key].Failed) { $status = "FAILED" }
    [pscustomobject]@{
        Executable = $exeName
        Test       = $testName
        Status     = $status
        Runs       = $t.Count
        "Avg (ms)" = if ($avg -ne $null) { [Math]::Round($avg, 4) } else { "" }
        "Min (ms)" = if ($min -ne $null) { [Math]::Round($min, 4) } else { "" }
        "Std (ms)" = if ($std -ne $null) { [Math]::Round($std, 4) } else { "" }
        Check      = $results[$key].Check
    }
}

# Speed-up of each version relative to the first version of the same executable (V1 / V0).
$baseline = @{}
foreach ($row in $rows) {
    if (-not $baseline.ContainsKey($row.Executable) -and $row."Avg (ms)" -ne "") { $baseline[$row.Executable] = $row."Avg (ms)" }
}
foreach ($row in $rows) {
    $sp = ""
    if ($row."Avg (ms)" -ne "" -and $baseline.ContainsKey($row.Executable)) {
        $sp = "{0:N2}x" -f ($baseline[$row.Executable] / $row."Avg (ms)")
    }
    $row | Add-Member -NotePropertyName "Speedup" -NotePropertyValue $sp
}

Write-Host ""
Write-Host "=== Summary ($Runs run(s) per test; speed-up vs. the first version of each test) ===" -ForegroundColor Green
$gpu = (& nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2>$null)
if ($gpu) { Write-Host "GPU: $gpu" }
$rows | Format-Table Test, Status, Runs, "Avg (ms)", "Min (ms)", "Std (ms)", Speedup, Check -AutoSize | Out-String -Width 200 | Write-Host

$resultsDir = Join-Path $Root "results"
New-Item -ItemType Directory -Force -Path $resultsDir | Out-Null
$csv = Join-Path $resultsDir ("bench_{0}.csv" -f (Get-Date -Format "yyyyMMdd_HHmmss"))
$rows | Export-Csv -Path $csv -NoTypeInformation -Encoding UTF8
Write-Host "Saved: $csv"

$failed = @($rows | Where-Object { $_.Status -ne "OK" })
if ($failed.Count -gt 0) {
    Write-Host ("{0} test(s) FAILED" -f $failed.Count) -ForegroundColor Red
    exit 1
}
Write-Host "All tests passed." -ForegroundColor Green
