@echo off
REM Runs the remaining final-protocol runs (plus P0/P1 baselines at seed 42) one after another (within-modality mixing).
REM Start it only AFTER J1 seed 42 has finished. Run from C:\Research\retfound_q2l
REM in the (mmrdr) environment:   run_remaining.bat
REM If the computer restarts, run it again: finished runs are skipped
REM (their results.json exists) and an interrupted run resumes from its checkpoint.

set W=C:/Research/retfound_q2l/weights/RETFound_mae_meh.pth

call :run j5 42
call :run p0 42
call :run p1 42
call :run j0 52
call :run j1 52
call :run j5 52
call :run j0 62
call :run j1 62
call :run j5 62
echo.
echo ALL RUNS FINISHED
goto :eof

:run
if exist outputs\exp_%1_wm_s%2\predictions.npz (
    echo Skipping %1 seed %2: already done
    goto :eof
)
echo.
echo ===== %1 seed %2 started %date% %time% =====
if not exist outputs\exp_%1_wm_s%2\results.json (
    python train.py --experiment %1 --mix-within-modality --train-seed %2 --project-root . --backbone-weights %W% --num-workers 4
)
python save_predictions.py --experiment %1 --mix-within-modality --train-seed %2 --backbone-weights %W%
echo ===== %1 seed %2 finished %date% %time% =====
goto :eof
