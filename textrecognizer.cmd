@echo off
rem Windows launcher: .\textrecognizer.cmd image.png
rem Uses the project's .venv if there is one; otherwise, uses python.
setlocal
set "ROOT=%~dp0"
set "PYTHON=python"
if exist "%ROOT%.venv\Scripts\python.exe" set "PYTHON=%ROOT%.venv\Scripts\python.exe"
rem Do not leave an empty entry at the end, because Python treats it as the current folder.
if defined PYTHONPATH (set "PYTHONPATH=%ROOT%src;%PYTHONPATH%") else (set "PYTHONPATH=%ROOT%src")
rem -P stops Python from importing .py files from the current folder.
"%PYTHON%" -P -m textrecognizer_cli %*
exit /b %ERRORLEVEL%
