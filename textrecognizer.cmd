@echo off
rem Windows launcher: .\textrecognizer.cmd image.png
rem Uses the project's .venv if there is one; otherwise, uses python.
setlocal
set "ROOT=%~dp0"
set "PYTHON=python"
if exist "%ROOT%.venv\Scripts\python.exe" set "PYTHON=%ROOT%.venv\Scripts\python.exe"
set "PYTHONPATH=%ROOT%src;%PYTHONPATH%"
"%PYTHON%" -m textrecognizer_cli %*
exit /b %ERRORLEVEL%
