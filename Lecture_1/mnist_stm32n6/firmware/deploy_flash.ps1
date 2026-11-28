# Compila FSBL + applicazione, li firma e li scrive nella flash esterna della
# scheda per l'avvio autonomo (senza PC). Da rifare solo quando cambia il
# firmware; l'FSBL raramente cambia (basta la prima volta).
#
# Va eseguito in modalita' sviluppo (BOOT1 a destra, poi spegni/riaccendi).
# Dopo l'esecuzione: BOOT0 e BOOT1 entrambi a sinistra, poi stacca e riattacca
# l'alimentazione (il solo RESET non basta).
param(
  [switch]$SkipFsbl   # salta la ricompilazione/riscrittura dell'FSBL (di solito non cambia)
)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$prog  = "C:\Program Files\STMicroelectronics\STM32Cube\STM32CubeProgrammer\bin"
$cli   = "$prog\STM32_Programmer_CLI.exe"
$sign  = "$prog\STM32_SigningTool_CLI.exe"
$stldr = "$prog\ExternalLoader\MX66UW1G45G_STM32N6570-DK.stldr"

function Invoke-Checked($exe, $argsList) {
  & $exe @argsList
  if ($LASTEXITCODE -ne 0) { throw "$exe ha restituito $LASTEXITCODE" }
}

$ide = "C:\ST\STM32CubeIDE_2.2.0\STM32CubeIDE\plugins"
$make = (Get-ChildItem "$ide\com.st.stm32cube.ide.mcu.externaltools.make.win32_*\tools\bin" -Directory | Select-Object -First 1).FullName
$gcc  = (Get-ChildItem "$ide\com.st.stm32cube.ide.mcu.externaltools.gnu-tools-for-stm32.*.win32_*\tools\bin" -Directory | Select-Object -Last 1).FullName
$env:PATH = "$make;$gcc;$env:PATH"

if (-not $SkipFsbl) {
  Push-Location fsbl
  & "$make\make.exe" -j8 2>&1 | ForEach-Object { "$_" }
  if ($LASTEXITCODE -ne 0) { Pop-Location; throw "Build FSBL fallita" }
  Pop-Location
  Write-Host "== Firmo FSBL ==" -ForegroundColor Cyan
  Invoke-Checked $sign @("-bin","fsbl\build\fsbl.bin","-nk","-of","0x80000000","-t","fsbl",
    "-o","fsbl\build\fsbl-trusted.bin","-hv","2.3","-dump","fsbl\build\fsbl-trusted.bin","-align")
  Write-Host "== Scrivo FSBL in flash (0x70000000) ==" -ForegroundColor Cyan
  Invoke-Checked $cli @("-c","port=SWD","mode=HOTPLUG","ap=1","-el",$stldr,
    "-d","fsbl\build\fsbl-trusted.bin","0x70000000","-v")
}

Write-Host "== Compilo applicazione (FLASH_BOOT=1) ==" -ForegroundColor Cyan
& "$make\make.exe" -j8 FLASH_BOOT=1 2>&1 | ForEach-Object { "$_" }
if ($LASTEXITCODE -ne 0) { throw "Build applicazione fallita" }

Write-Host "== Firmo applicazione ==" -ForegroundColor Cyan
Invoke-Checked $sign @("-bin","build_flash\mnist_stm32_flash.bin","-nk","-of","0x80000000","-t","fsbl",
  "-o","build_flash\mnist_stm32_flash-trusted.bin","-hv","2.3",
  "-dump","build_flash\mnist_stm32_flash-trusted.bin","-align")

Write-Host "== Scrivo applicazione in flash (0x70100000) ==" -ForegroundColor Cyan
Invoke-Checked $cli @("-c","port=SWD","mode=HOTPLUG","ap=1","-el",$stldr,
  "-d","build_flash\mnist_stm32_flash-trusted.bin","0x70100000","-v")

Write-Host "`nFatto. Metti BOOT0 e BOOT1 a sinistra, poi stacca e riattacca l'alimentazione." -ForegroundColor Green
