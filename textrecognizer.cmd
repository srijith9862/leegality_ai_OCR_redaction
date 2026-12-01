@echo off
rem Windows launcher for Command Prompt: textrecognizer.cmd "image.png"
rem Put quotes around the filename. In PowerShell, use .venv\Scripts\textrecognizer.exe
rem instead (see README.md): PowerShell passes filenames to batch files without
rem quotes, so characters such as & in a filename could run other commands.
setlocal
set "ROOT=%~dp0"
set "PYTHON=python"
if exist "%ROOT%.venv\Scripts\python.exe" set "PYTHON=%ROOT%.venv\Scripts\python.exe"
rem Only the project's own src folder is used, so an inherited PYTHONPATH cannot add other code.
set "PYTHONPATH=%ROOT%src"
"%PYTHON%" -c "import sys; sys.exit(sys.version_info < (3, 12))" 2>nul || (echo error: Python 3.12 or later is needed. Create .venv as described in README.md. 1>&2& exit /b 1)
rem -P stops Python from importing .py files from the current folder.
"%PYTHON%" -P -m textrecognizer_cli %*
exit /b %ERRORLEVEL%
