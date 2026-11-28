# Compila il firmware con make + arm-none-eabi-gcc inclusi in STM32CubeIDE
#   .\build.ps1          compila
#   .\build.ps1 clean    pulisce
$ErrorActionPreference = "Stop"
$ide = "C:\ST\STM32CubeIDE_2.2.0\STM32CubeIDE\plugins"
$make = (Get-ChildItem "$ide\com.st.stm32cube.ide.mcu.externaltools.make.win32_*\tools\bin" -Directory | Select-Object -First 1).FullName
$gcc  = (Get-ChildItem "$ide\com.st.stm32cube.ide.mcu.externaltools.gnu-tools-for-stm32.*.win32_*\tools\bin" -Directory | Select-Object -Last 1).FullName
$env:PATH = "$make;$gcc;$env:PATH"
$ErrorActionPreference = "Continue"   # i warning di gcc arrivano su stderr
Push-Location $PSScriptRoot
try { & "$make\make.exe" -j8 @args 2>&1 | ForEach-Object { "$_" } } finally { Pop-Location }
exit $LASTEXITCODE
