[CmdletBinding()]
param(
    [string]$ApiHost = "127.0.0.1",
    [int]$ApiPort = 8000,
    [string]$ModelHost = "127.0.0.1",
    [int]$ModelPort = 8888,
    [ValidateSet("", "24gb", "16gb", "12gb", "6gb", "custom")]
    [string]$ModelPreset = "",
    [string]$Model = "",
    [string]$ModelVariant = "",
    [string]$ApiKey = "sk-no-key-required",
    [string]$VenvPath = ".venv",
    [int]$ContextSize = 8192,
    [int]$GpuLayers = 99,
    [int]$ModelReadyTimeoutSec = 1800,
    [switch]$InstallLlamaCpp,
    [switch]$SkipDependencyInstall,
    [switch]$SkipModelServer,
    [switch]$MockOnly,
    [switch]$NoBrowser,
    [switch]$Reload,
    [switch]$CheckOnly
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$ProjectRoot = $PSScriptRoot
Set-Location $ProjectRoot

$ModelPresets = @{
    "24gb" = @{
        Model = "unsloth/Qwen3.6-35B-A3B-MTP-GGUF"
        Variant = "UD-Q4_K_M"
        ContextSize = 8192
    }
    "16gb" = @{
        Model = "unsloth/Qwen3.5-9B-GGUF"
        Variant = "Q8_0"
        ContextSize = 8192
    }
    "12gb" = @{
        Model = "unsloth/Qwen3.5-9B-GGUF"
        Variant = "UD-Q4_K_XL"
        ContextSize = 8192
    }
    "6gb" = @{
        Model = "unsloth/Qwen3.5-4B-GGUF"
        Variant = "UD-Q4_K_XL"
        ContextSize = 4096
    }
}

if (-not $MockOnly -and -not $ModelPreset) {
    throw "Choose a model explicitly with -ModelPreset 24gb|16gb|12gb|6gb, or use -ModelPreset custom with -Model and -ModelVariant. This prevents accidental large model downloads."
}

if ($ModelPreset -and $ModelPreset -ne "custom") {
    $preset = $ModelPresets[$ModelPreset]
    if (-not $PSBoundParameters.ContainsKey("Model")) {
        $Model = $preset.Model
    }
    if (-not $PSBoundParameters.ContainsKey("ModelVariant")) {
        $ModelVariant = $preset.Variant
    }
    if (-not $PSBoundParameters.ContainsKey("ContextSize")) {
        $ContextSize = $preset.ContextSize
    }
}

if (-not $MockOnly -and (-not $Model -or -not $ModelVariant)) {
    throw "Set -Model and -ModelVariant, or use -ModelPreset 24gb|16gb|12gb|6gb."
}

function Write-Step {
    param([string]$Message)
    Write-Host ("[{0}] {1}" -f (Get-Date -Format "HH:mm:ss"), $Message)
}

function Get-CommandPath {
    param([string]$Name)
    $command = Get-Command $Name -ErrorAction SilentlyContinue
    if ($null -eq $command) {
        return $null
    }
    return $command.Source
}

function Test-TcpPort {
    param(
        [string]$HostName,
        [int]$Port
    )
    $client = [System.Net.Sockets.TcpClient]::new()
    try {
        $async = $client.BeginConnect($HostName, $Port, $null, $null)
        if (-not $async.AsyncWaitHandle.WaitOne(1000, $false)) {
            return $false
        }
        $client.EndConnect($async)
        return $true
    }
    catch {
        return $false
    }
    finally {
        $client.Dispose()
    }
}

function Test-HttpReady {
    param(
        [string]$Url,
        [hashtable]$Headers = @{}
    )
    try {
        Invoke-RestMethod -Uri $Url -Method Get -Headers $Headers -TimeoutSec 2 | Out-Null
        return $true
    }
    catch {
        return $false
    }
}

function Wait-HttpReady {
    param(
        [string]$Url,
        [hashtable]$Headers = @{},
        [int]$TimeoutSec
    )
    $deadline = (Get-Date).AddSeconds($TimeoutSec)
    while ((Get-Date) -lt $deadline) {
        if (Test-HttpReady -Url $Url -Headers $Headers) {
            return $true
        }
        Start-Sleep -Seconds 5
    }
    return $false
}

function Resolve-PythonLauncher {
    $py = Get-CommandPath "py"
    if ($py) {
        foreach ($version in @("-3.11", "-3.12", "-3.13")) {
            & $py $version -c "import sys; raise SystemExit(0 if (3, 11) <= sys.version_info[:2] < (3, 14) else 1)" 2>$null
            if ($LASTEXITCODE -eq 0) {
                return @($py, $version)
            }
        }
    }
    $python = Get-CommandPath "python"
    if ($python) {
        & $python -c "import sys; raise SystemExit(0 if (3, 11) <= sys.version_info[:2] < (3, 14) else 1)" 2>$null
        if ($LASTEXITCODE -ne 0) {
            throw "python is available, but it is not Python 3.11-3.13. Install a compatible Python version."
        }
        return @($python)
    }
    throw "Python was not found. Install Python 3.11-3.13, then rerun this script."
}

function Invoke-Python {
    param(
        [string[]]$Launcher,
        [string[]]$Arguments
    )
    $exe = $Launcher[0]
    $prefixArgs = @()
    if ($Launcher.Length -gt 1) {
        $prefixArgs = $Launcher[1..($Launcher.Length - 1)]
    }
    & $exe @prefixArgs @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Python command failed: $exe $($prefixArgs -join ' ') $($Arguments -join ' ')"
    }
}

$BaseUrl = "http://{0}:{1}/v1" -f $ModelHost, $ModelPort
$AppUrl = "http://{0}:{1}/" -f $ApiHost, $ApiPort
$ModelSpec = if ($MockOnly -and (-not $Model) -and (-not $ModelVariant)) { "mock-only" } else { "{0}:{1}" -f $Model, $ModelVariant }
$LogDir = Join-Path $ProjectRoot "data\logs"
$VenvPython = Join-Path $ProjectRoot (Join-Path $VenvPath "Scripts\python.exe")
$TorchCudaIndexUrl = "https://download.pytorch.org/whl/cu128"
$TorchPackages = @(
    "torch==2.8.0",
    "torchvision==0.23.0",
    "torchaudio==2.8.0"
)

Write-Step "Local B2B article UI launcher"
Write-Host "Project: $ProjectRoot"
Write-Host "App UI:  $AppUrl"
Write-Host "Preset:  $ModelPreset"
Write-Host "Model:   $ModelSpec"
Write-Host "Model API: $BaseUrl"

if ($MockOnly) {
    $SkipModelServer = $true
    Write-Warning "MockOnly skips the model server. In the UI, choose provider=mock for Article and Opportunity."
}

$env:UNSLOTH_API_KEY = $ApiKey
$env:UNSLOTH_BASE_URL = $BaseUrl
$env:UNSLOTH_MODEL = $Model
$env:PYTHONPATH = $ProjectRoot

if (-not $SkipDependencyInstall) {
    if (-not (Test-Path -LiteralPath $VenvPython)) {
        Write-Step "Creating Python virtual environment at $VenvPath"
        $launcher = Resolve-PythonLauncher
        Invoke-Python -Launcher $launcher -Arguments @("-m", "venv", $VenvPath)
    }

    Write-Step "Installing Python app dependencies"
    & $VenvPython -m pip install --upgrade pip
    if ($LASTEXITCODE -ne 0) {
        throw "pip upgrade failed."
    }
    Write-Step "Installing CUDA-enabled PyTorch dependencies"
    & $VenvPython -m pip install @TorchPackages --index-url $TorchCudaIndexUrl
    if ($LASTEXITCODE -ne 0) {
        throw "CUDA PyTorch install failed."
    }
    & $VenvPython -m pip install -r requirements.txt
    if ($LASTEXITCODE -ne 0) {
        throw "pip install failed."
    }
}
elseif (-not (Test-Path -LiteralPath $VenvPython)) {
    if (-not $CheckOnly) {
        throw "Virtual environment not found at $VenvPython. Rerun without -SkipDependencyInstall."
    }
    Write-Warning "Virtual environment not found at $VenvPython. Check-only mode is continuing without it."
}

if (-not $SkipModelServer) {
    $modelsUrl = "$BaseUrl/models"
    $headers = @{ Authorization = "Bearer $ApiKey" }

    if (Test-HttpReady -Url $modelsUrl -Headers $headers) {
        Write-Step "Reusing existing OpenAI-compatible model server at $BaseUrl"
    }
    elseif (Test-TcpPort -HostName $ModelHost -Port $ModelPort) {
        throw "Port $ModelPort is occupied, but $modelsUrl is not responding as an OpenAI-compatible model endpoint."
    }
    else {
        $llamaServer = Get-CommandPath "llama-server"
        if (-not $llamaServer -and $InstallLlamaCpp) {
            $winget = Get-CommandPath "winget"
            if (-not $winget) {
                throw "winget was not found. Install llama.cpp manually, or install winget first."
            }
            Write-Step "Installing llama.cpp with winget"
            & $winget install llama.cpp --accept-package-agreements --accept-source-agreements
            if ($LASTEXITCODE -ne 0) {
                throw "winget failed to install llama.cpp. Install it manually and rerun."
            }
            $env:Path = [Environment]::GetEnvironmentVariable("Path", "Machine") + ";" + [Environment]::GetEnvironmentVariable("Path", "User")
            $llamaServer = Get-CommandPath "llama-server"
        }

        if (-not $llamaServer) {
            throw "llama-server was not found. Install it with `winget install llama.cpp`, or rerun with -InstallLlamaCpp."
        }

        New-Item -ItemType Directory -Path $LogDir -Force | Out-Null
        $stdoutLog = Join-Path $LogDir "llama-server.out.log"
        $stderrLog = Join-Path $LogDir "llama-server.err.log"
        if (Test-Path -LiteralPath $stdoutLog) {
            Remove-Item -LiteralPath $stdoutLog -Force
        }
        if (Test-Path -LiteralPath $stderrLog) {
            Remove-Item -LiteralPath $stderrLog -Force
        }

        $serverArgs = @(
            "-hf", $ModelSpec,
            "--host", $ModelHost,
            "--port", [string]$ModelPort,
            "--alias", $Model,
            "-c", [string]$ContextSize,
            "-ngl", [string]$GpuLayers
        )
        Write-Step "Starting llama-server. First run may download a large GGUF model."
        Write-Host "llama-server logs:"
        Write-Host "  $stdoutLog"
        Write-Host "  $stderrLog"
        $process = Start-Process `
            -FilePath $llamaServer `
            -ArgumentList $serverArgs `
            -WorkingDirectory $ProjectRoot `
            -RedirectStandardOutput $stdoutLog `
            -RedirectStandardError $stderrLog `
            -WindowStyle Hidden `
            -PassThru

        Write-Step "Waiting for model endpoint on $modelsUrl"
        if (-not (Wait-HttpReady -Url $modelsUrl -Headers $headers -TimeoutSec $ModelReadyTimeoutSec)) {
            if (-not $process.HasExited) {
                Stop-Process -Id $process.Id -Force
            }
            throw "Model server did not become ready within $ModelReadyTimeoutSec seconds. Check $stderrLog."
        }
        Write-Step "Model endpoint is ready"
    }
}

if ($CheckOnly) {
    Write-Step "Check-only mode complete; not starting the FastAPI UI."
    exit 0
}

$healthUrl = "http://{0}:{1}/healthz" -f $ApiHost, $ApiPort
if (Test-HttpReady -Url $healthUrl) {
    Write-Step "Web UI already running at $AppUrl"
    if (-not $NoBrowser) {
        Start-Process $AppUrl
    }
    exit 0
}
elseif (Test-TcpPort -HostName $ApiHost -Port $ApiPort) {
    throw "Port $ApiPort is already in use, but $healthUrl is not this app. Rerun with a different -ApiPort."
}

if ($ModelPort -ne 8888) {
    Write-Warning "The static UI defaults to http://localhost:8888/v1. Change the Base URL field in the UI to $BaseUrl."
}

Write-Step "Starting FastAPI UI. Stop it with Ctrl+C."
if (-not $NoBrowser) {
    Start-Process $AppUrl
}

$apiArgs = @("-m", "tools.run_api", "--host", $ApiHost, "--port", [string]$ApiPort)
if ($Reload) {
    $apiArgs += "--reload"
}
& $VenvPython @apiArgs
