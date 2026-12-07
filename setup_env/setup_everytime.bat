REM create shortcut: cmd.exe /k "E:\Robotics\VLM_Robotics\language-models-trajectory-generators\setup_env\setup_everytime.bat"

REM Try common install locations
if exist "%USERPROFILE%\miniconda3\Scripts\activate.bat" (
    call "%USERPROFILE%\miniconda3\Scripts\activate.bat" vlm_traj
    goto done
)

if exist "%LOCALAPPDATA%\miniconda3\Scripts\activate.bat" (
    call "%LOCALAPPDATA%\miniconda3\Scripts\activate.bat" vlm_traj
    goto done
)

REM Work PC
if exist "C:\ProgramData\miniconda3\Scripts\activate.bat" (
    call "C:\ProgramData\miniconda3\Scripts\activate.bat" vlm_traj
    goto done
)


echo ERROR: Could not find a Conda installation.
echo Tried USERPROFILE, LOCALAPPDATA
exit /b 1

:done
echo Activated vlm_traj


@echo off

REM --- Detect ROBOTICS_HOME ---
if exist "E:\Robotics\" (
    set ROBOTICS_HOME=E:\Robotics
) else if exist "D:\NLP\Robotics\" (
    set ROBOTICS_HOME=D:\NLP\Robotics
) else (
    echo ERROR: Could not find Robotics folder.
    echo Checked:
    echo   E:\Robotics
    echo   D:\NLP\Robotics
    echo.
    echo Please make sure one of these paths exists.
    pause
    exit /b 1
)

echo Using ROBOTICS_HOME=%ROBOTICS_HOME%

REM --- Navigate to project ---
cd /d "%ROBOTICS_HOME%\VLM_Robotics\language-models-trajectory-generators"

REM --- Find llm_providers beside Robotics or under NLP on the same drive ---
if defined NLP_HOME if not exist "%NLP_HOME%\llm_providers\" set "NLP_HOME="
if not defined NLP_HOME (
    for %%I in ("%ROBOTICS_HOME%\..") do (
        set "NLP_HOME=%%~fI"
        if not exist "%%~fI\llm_providers\" if exist "%%~dI\NLP\llm_providers\" set "NLP_HOME=%%~dI\NLP"
    )
)
echo Using NLP_HOME="%NLP_HOME%"

REM --- robotic_perception + llm_providers repos py path ---
for %%I in ("%NLP_HOME%\llm_providers") do set "PYTHONPATH=%ROBOTICS_HOME%\VLM_Robotics\robotic_perception;%ROBOTICS_HOME%\VLM_Robotics\language-models-trajectory-generators;%%~fI"

REM --- Red ERROR for every PYTHONPATH repo folder that is missing ---
for /F %%a in ('echo prompt $E ^| cmd') do set "ESC=%%a"
for %%P in ("%PYTHONPATH:;=" "%") do (
    if not exist "%%~P\" echo %ESC%[91mERROR: PYTHONPATH repo folder not found: %%~P%ESC%[0m
)

REM --- Activate conda environment ---
call conda activate vlm_traj

REM --- Optional git pull: ask only if the upstream branch has new commits ---
echo.
set gitbehind=0
set gitchoice=
git fetch --quiet 2>nul
for /f %%N in ('git rev-list --count "HEAD..@{u}" 2^>nul') do set gitbehind=%%N
if "%gitbehind%"=="0" (
    echo No git pull needed - up to date with upstream ^(or no upstream^).
    goto after_pull
)
echo %gitbehind% new upstream commit^(s^):
git --no-pager log --oneline -n 10 "HEAD..@{u}"
set /p gitchoice=Do you want to run git pull? (y/n): 
if /i "%gitchoice%"=="y" git pull
:after_pull

echo.
echo Git status:
git status
echo.
echo copilot --add-dir "%ROBOTICS_HOME%\VLM_Robotics\robotic_perception"
echo python main.py --task door -lm copilot-claude-opus-5.5 -r franka --sim pybullet --seg-provider moondream  --review-provider vlm:copilot-gpt-6.1-terra --delete-images --planner-perception-vlm copilot-gpt-6.1-terra --reasoning-effort medium
echo Environment ready.
