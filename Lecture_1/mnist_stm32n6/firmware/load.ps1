# Carica build\mnist_stm32.elf nella RAM della STM32N6570-DK e lo avvia.
#
# Prerequisiti:
#   - scheda collegata col cavo USB-C sul connettore "STLINK" (CN6)
#   - BOOT1 a destra (modalita' sviluppo), poi staccare e riattaccare l'alimentazione
#
# Il programma gira dalla RAM: dopo un reset o uno spegnimento va ricaricato.
$ErrorActionPreference = "Stop"
$ide  = "C:\ST\STM32CubeIDE_2.2.0\STM32CubeIDE\plugins"
$srv  = (Get-ChildItem "$ide\com.st.stm32cube.ide.mcu.externaltools.stlink-gdb-server.win32_*\tools\bin\ST-LINK_gdbserver.exe" | Select-Object -First 1).FullName
$gdb  = (Get-ChildItem "$ide\com.st.stm32cube.ide.mcu.externaltools.gnu-tools-for-stm32.*.win32_*\tools\bin\arm-none-eabi-gdb.exe" | Select-Object -Last 1).FullName
$prog = "C:\Program Files\STMicroelectronics\STM32Cube\STM32CubeProgrammer\bin"
$elf  = Join-Path $PSScriptRoot "build\mnist_stm32.elf"
if (-not (Test-Path $elf)) { throw "Manca $elf : esegui prima .\build.ps1" }

# Stesso avvio del gdbserver usato dagli script N6 di ST Edge AI
$server = Start-Process -FilePath $srv -PassThru -WindowStyle Hidden -ArgumentList @(
  "-d", "--frequency", "2000", "--apid", "1", "--port-number", "61234", "-cp", "`"$prog`"")
Start-Sleep -Seconds 3
$ErrorActionPreference = "Continue"   # gdb scrive avvisi su stderr
try {
  & $gdb -batch -nx ($elf -replace '\\','/') `
    -ex "target remote 127.0.0.1:61234" `
    -ex "monitor halt" `
    -ex "load" `
    -ex "compare-sections" `
    -ex "detach" `
    -ex "quit" 2>&1 | ForEach-Object { "$_" }
  if ($LASTEXITCODE -ne 0) { throw "gdb ha restituito $LASTEXITCODE" }
  Write-Host "`nFirmware caricato e avviato." -ForegroundColor Green
} finally {
  Start-Sleep -Seconds 1
  if (-not $server.HasExited) { Stop-Process -Id $server.Id -Force }
}
