@echo off
setlocal EnableExtensions DisableDelayedExpansion

set "launcher=%CONDA_EXE%"
if exist "%launcher%" goto launch
for %%I in (conda.exe conda.bat) do if not "%%~$PATH:I"=="" (
    set "launcher=%%~$PATH:I"
    goto launch
)
rem Explorer may start without Conda on PATH.
for %%D in ("%USERPROFILE%" "%LOCALAPPDATA%" "%ProgramData%") do (
    for %%N in (miniconda3 anaconda3 miniforge3) do (
        if exist "%%~D\%%N\Scripts\conda.exe" (
            set "launcher=%%~D\%%N\Scripts\conda.exe"
            goto launch
        )
    )
)
echo Conda was not found. Run this launcher from a Conda Prompt or see README.md.
goto failed

:launch
pushd "%~dp0" || goto failed
call "%launcher%" run --no-capture-output -n almanac python main.py gui
set "result=%errorlevel%"
popd
if "%result%"=="0" exit /b 0
echo Could not run the almanac GUI. See the error above and the setup in README.md.
pause
exit /b %result%

:failed
pause
exit /b 1
