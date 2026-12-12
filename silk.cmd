@echo off
rem SILK launcher: works from any directory.
setlocal
set "PYTHONPATH=%~dp0;%PYTHONPATH%"
python -m silk.console %*
exit /b %ERRORLEVEL%
