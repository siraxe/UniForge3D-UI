# Download the Windows build used by the six-view texture renderer.
$ErrorActionPreference = "Stop"

if ([Environment]::OSVersion.Platform -ne [PlatformID]::Win32NT) {
    throw "This script supports Windows only. On Linux, run bash scripts/download_blender.sh."
}

$RepoRoot = Split-Path -Parent $PSScriptRoot
$DownloadDir = Join-Path $RepoRoot ".local/blender"
$Version = "4.1.1"
$BuildName = "blender-$Version-windows-x64"
$Url = "https://download.blender.org/release/Blender4.1/$BuildName.zip"
$TargetDir = Join-Path $DownloadDir $BuildName
$Executable = Join-Path $TargetDir "blender.exe"

if (Test-Path -LiteralPath $Executable -PathType Leaf) {
    Write-Host "Blender $Version is already installed: $Executable"
    exit 0
}
if (Test-Path -LiteralPath $TargetDir) {
    throw "The target directory exists without blender.exe: $TargetDir. Move it aside before retrying."
}

New-Item -ItemType Directory -Path $DownloadDir -Force | Out-Null
$StagingDir = Join-Path $DownloadDir ([IO.Path]::GetRandomFileName())
New-Item -ItemType Directory -Path $StagingDir | Out-Null
$Archive = Join-Path $StagingDir "$BuildName.zip"

try {
    Write-Host "Downloading Blender $Version from $Url"
    Invoke-WebRequest -Uri $Url -OutFile $Archive -UseBasicParsing
    Write-Host "Extracting Blender $Version..."
    Expand-Archive -LiteralPath $Archive -DestinationPath $StagingDir
    $ExtractedDir = Join-Path $StagingDir $BuildName
    if (-not (Test-Path -LiteralPath (Join-Path $ExtractedDir "blender.exe") -PathType Leaf)) {
        throw "The Blender archive did not contain the expected blender.exe."
    }
    Move-Item -LiteralPath $ExtractedDir -Destination $TargetDir
} finally {
    Remove-Item -LiteralPath $StagingDir -Recurse -Force
}

Write-Host "Blender $Version is ready: $Executable"
Write-Host "The texture pipeline will find it automatically."
