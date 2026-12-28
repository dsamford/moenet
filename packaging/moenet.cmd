@echo off
setlocal
"%~dp0bin\node.exe" "%~dp0tools\gpu-cli.mjs" %*
exit /b %errorlevel%
