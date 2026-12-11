<#
  freetext2speech for Windows: one command sets everything up and starts the app.

    powershell -ExecutionPolicy Bypass -File .\freetext2speech.ps1
        First run: installs everything (10-20 minutes, large downloads), then opens the web page.
        Next runs: starts in a few seconds.

    powershell -ExecutionPolicy Bypass -File .\freetext2speech.ps1 generate examples\story.txt -v voice.mp3 --i-have-permission
        Any other arguments are passed to the freetext2speech command line tool.

  Options for this script (put them first):
    --cpu          install and run the CPU edition even if an NVIDIA GPU exists
    --reinstall    delete and rebuild the environment
    --setup-only   install, check, and stop

  Needs Windows 10/11 and Python 3.12 (the script offers to install it with winget).
  Works in Windows PowerShell 5.1 and PowerShell 7. Keep this file ASCII-only.
#>

$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot

$forceCpu = $false
$reinstall = $false
$setupOnly = $false
$cli = @()
foreach ($a in $args) {
    if ($a -eq "--cpu") { $forceCpu = $true }
    elseif ($a -eq "--reinstall") { $reinstall = $true }
    elseif ($a -eq "--setup-only") { $setupOnly = $true }
    else { $cli += $a }
}

$TorchVersion = "2.11.0"
$CudaIndex = "https://download.pytorch.org/whl/cu128"
$CpuIndex = "https://download.pytorch.org/whl/cpu"
$PythonVersions = @("3.12", "3.11")

function Step($text) {
    Write-Host ""
    Write-Host "== $text" -ForegroundColor Cyan
}

function Fail($text) {
    Write-Host ""
    Write-Host "ERROR: $text" -ForegroundColor Red
    exit 1
}

function Run($exe, [string[]]$arguments) {
    & $exe @arguments
    if ($LASTEXITCODE -ne 0) {
        Fail ("This command failed: " + $exe + " " + ($arguments -join " "))
    }
}

function Find-Python {
    $previous = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        foreach ($v in $PythonVersions) {
            $path = $null
            try { $path = & py "-$v" -c "import sys; print(sys.executable)" 2>$null } catch { $path = $null }
            if ($path -and (Test-Path -LiteralPath ([string]$path))) { return [string]$path }
        }
    } finally {
        $ErrorActionPreference = $previous
    }
    return $null
}

function Get-GpuName {
    $previous = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        $name = & nvidia-smi --query-gpu=name --format=csv,noheader 2>$null | Select-Object -First 1
        if ($name) { return ([string]$name).Trim() }
    } catch {
    } finally {
        $ErrorActionPreference = $previous
    }
    return ""
}

function Test-Gpu($python) {
    $previous = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        $text = (& $python -m freetext2speech gpu 2>&1 | Out-String)
    } finally {
        $ErrorActionPreference = $previous
    }
    Write-Host $text
    return ($text -match "Usable GPU\s*:\s*yes")
}

# ---------------------------------------------------------------- Python
Step "Looking for Python 3.12"
$basePython = Find-Python
if (-not $basePython) {
    Write-Host "Python 3.12 (64-bit) was not found."
    if (Get-Command winget -ErrorAction SilentlyContinue) {
        $answer = Read-Host "Install Python 3.12 now with winget? [Y/n]"
        if ($answer -eq "" -or $answer -match "^[Yy]") {
            & winget install --id Python.Python.3.12 -e --accept-package-agreements --accept-source-agreements
            $basePython = Find-Python
        }
    }
    if (-not $basePython) {
        Fail "Install Python 3.12 (64-bit) from https://www.python.org/downloads/windows/ and run this again."
    }
}
Write-Host "Using $basePython"

# ---------------------------------------------------------------- environment
$venv = Join-Path $PSScriptRoot ".venv"
$venvPython = Join-Path $venv "Scripts\python.exe"
$marker = Join-Path $venv "freetext2speech.installed"

if ($reinstall -and (Test-Path -LiteralPath $venv)) {
    Step "Removing the old environment"
    Remove-Item -LiteralPath $venv -Recurse -Force
}

if (Test-Path -LiteralPath $venvPython) {
    $found = (& $venvPython -c "import sys; print('%d.%d' % sys.version_info[:2])").Trim()
    if ($PythonVersions -notcontains $found) {
        Step "The existing .venv uses Python $found, which is not supported. Rebuilding it"
        Remove-Item -LiteralPath $venv -Recurse -Force
    }
}

if (-not (Test-Path -LiteralPath $venvPython)) {
    Step "Creating the environment (.venv)"
    Run $basePython @("-m", "venv", $venv)
}

# ---------------------------------------------------------------- what to install
$gpuName = ""
if (-not $forceCpu) { $gpuName = Get-GpuName }
if ($gpuName) {
    $mode = "gpu"
    Write-Host "NVIDIA GPU found: $gpuName" -ForegroundColor Green
} else {
    $mode = "cpu"
    Write-Host "No NVIDIA GPU in use: installing the CPU edition." -ForegroundColor Yellow
}

$stamp = $mode + "|" + (Get-FileHash -LiteralPath (Join-Path $PSScriptRoot "pyproject.toml") -Algorithm SHA256).Hash
$installed = ""
if (Test-Path -LiteralPath $marker) { $installed = (Get-Content -LiteralPath $marker -Raw).Trim() }

if ($installed -ne $stamp) {
    Step "Installing ($mode edition). This takes a while the first time"
    Run $venvPython @("-m", "pip", "install", "--disable-pip-version-check", "--upgrade", "pip")
    if ($mode -eq "gpu") {
        Run $venvPython @("-m", "pip", "install", "torch==$TorchVersion", "torchaudio==$TorchVersion", "--index-url", $CudaIndex)
        Run $venvPython @("-m", "pip", "install", "-e", ".[qwen,web]")
    } else {
        Run $venvPython @("-m", "pip", "install", "torch==$TorchVersion", "torchaudio==$TorchVersion", "--index-url", $CpuIndex)
        Run $venvPython @("-m", "pip", "install", "-e", ".[pocket,web]")
    }

    Step "Checking the installation"
    $usable = Test-Gpu $venvPython
    if ($mode -eq "gpu" -and -not $usable) {
        Write-Host "The GPU is not usable yet. Reinstalling the CUDA build of PyTorch..." -ForegroundColor Yellow
        Run $venvPython @("-m", "pip", "install", "--force-reinstall", "--no-deps", "torch==$TorchVersion", "torchaudio==$TorchVersion", "--index-url", $CudaIndex)
        $usable = Test-Gpu $venvPython
        if (-not $usable) {
            Write-Host "Still no usable GPU. The app will run on the CPU." -ForegroundColor Yellow
            Write-Host "If the message above mentions a DLL, install the Visual C++ Redistributable:"
            Write-Host "  https://aka.ms/vs/17/release/vc_redist.x64.exe"
        }
    }
    Set-Content -LiteralPath $marker -Value $stamp
    Write-Host "Setup finished." -ForegroundColor Green
}

if ($setupOnly) { exit 0 }

# ---------------------------------------------------------------- run
if ($cli.Count -eq 0) {
    $cli = @("web", "--open")
    if ($forceCpu) { $cli += @("--device", "cpu") }
}

if ($mode -eq "cpu") {
    $token = Join-Path $env:USERPROFILE ".cache\huggingface\token"
    if (-not (Test-Path -LiteralPath $token)) {
        Write-Host ""
        Write-Host "Voice cloning on the CPU needs a one-time free Hugging Face login:" -ForegroundColor Yellow
        Write-Host "  1. Accept the terms at https://huggingface.co/kyutai/pocket-tts"
        Write-Host "  2. Run:  .\.venv\Scripts\hf.exe auth login"
    }
}

Step ("Starting: freetext2speech " + ($cli -join " "))
& $venvPython -m freetext2speech @cli
exit $LASTEXITCODE
