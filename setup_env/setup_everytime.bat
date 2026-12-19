@echo off
title robot: vlm_traj
REM create shortcut: cmd.exe /k "E:\Robotics\VLM_Robotics\language-models-trajectory-generators\setup_env\setup_everytime.bat"

for %%I in ("%~dp0..") do set "PROJECT_HOME=%%~fI"
for %%I in ("%PROJECT_HOME%\..\..") do set "ROBOTICS_HOME=%%~fI"

REM --- Prefer the project-local Conda prefix; fall back to the named environment ---
set "VLM_TRAJ_ENV=vlm_traj"
if exist "%PROJECT_HOME%\venvs\vlm_traj\conda-meta\history" if exist "%PROJECT_HOME%\venvs\vlm_traj\python.exe" set "VLM_TRAJ_ENV=%PROJECT_HOME%\venvs\vlm_traj"
if exist "%USERPROFILE%\miniconda3\Scripts\activate.bat" (
    call "%USERPROFILE%\miniconda3\Scripts\activate.bat" "%VLM_TRAJ_ENV%"
) else if exist "%LOCALAPPDATA%\miniconda3\Scripts\activate.bat" (
    call "%LOCALAPPDATA%\miniconda3\Scripts\activate.bat" "%VLM_TRAJ_ENV%"
) else if exist "C:\ProgramData\miniconda3\Scripts\activate.bat" (
    call "C:\ProgramData\miniconda3\Scripts\activate.bat" "%VLM_TRAJ_ENV%"
) else (
    where conda >nul 2>nul
    if errorlevel 1 (
        echo ERROR: Could not find a Conda installation.
        exit /b 1
    )
    call conda activate "%VLM_TRAJ_ENV%"
)
if errorlevel 1 (
    echo ERROR: Could not activate Conda environment "%VLM_TRAJ_ENV%".
    exit /b 1
)
echo Activated "%CONDA_PREFIX%"

REM Repair a stale certificate path inherited from a moved Conda environment.
if defined SSL_CERT_FILE if not exist "%SSL_CERT_FILE%" if exist "%CONDA_PREFIX%\Library\ssl\cacert.pem" set "SSL_CERT_FILE=%CONDA_PREFIX%\Library\ssl\cacert.pem"

REM --- Use the local Genesis interpreter for the simulator subprocess ---
if not defined GENESIS_PYTHON if not defined GENESIS_CONDA_ENV if exist "%PROJECT_HOME%\venvs\vlm_genesis\conda-meta\history" if exist "%PROJECT_HOME%\venvs\vlm_genesis\python.exe" set "GENESIS_PYTHON=%PROJECT_HOME%\venvs\vlm_genesis\python.exe"
if not defined MUJOCO_PYTHON if not defined MUJOCO_CONDA_ENV if exist "%PROJECT_HOME%\venvs\vlm_mujoco\Scripts\python.exe" set "MUJOCO_PYTHON=%PROJECT_HOME%\venvs\vlm_mujoco\Scripts\python.exe"
if not defined MOLMOSPACES_ASSETS for %%I in ("%PROJECT_HOME%") do set "MOLMOSPACES_ASSETS=%%~dI\molmo_assets"

REM --- Navigate to project ---
echo Using ROBOTICS_HOME="%ROBOTICS_HOME%"
cd /d "%PROJECT_HOME%"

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
for %%I in ("%NLP_HOME%\llm_providers") do set "PYTHONPATH=%PROJECT_HOME%\..\robotic_perception;%PROJECT_HOME%;%%~fI"
for %%I in ("%NLP_HOME%\llm_providers") do if /i not "%%~fI"=="D:\NLP\llm_providers" if exist "D:\NLP\llm_providers\" set "PYTHONPATH=%PYTHONPATH%;D:\NLP\llm_providers"

REM --- Red ERROR for every PYTHONPATH repo folder that is missing ---
for /F %%a in ('echo prompt $E ^| cmd') do set "ESC=%%a"
for %%P in ("%PYTHONPATH:;=" "%") do (
    if not exist "%%~P\" echo %ESC%[91mERROR: PYTHONPATH repo folder not found: %%~P%ESC%[0m
)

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
echo copilot --add-dir "%PROJECT_HOME%\..\robotic_perception"
echo python main.py --task door -lm copilot-claude-opus-5.5 -r franka --sim pybullet --seg-provider moondream  --review-provider vlm:copilot-gpt-6.1-terra --delete-images --planner-perception-vlm copilot-gpt-6.1-terra --reasoning-effort medium
echo python main.py --task molmospaces:open_drawer -c "open the drawer"
echo Environment ready.
