@echo off
REM Phase 2 runs, in priority order (within-modality mixing, final protocol).
REM Run from C:\Research\retfound_q2l in the (mmrdr) environment:   run_phase2.bat
REM Safe to rerun after a restart: finished runs are skipped and an
REM interrupted run resumes from its checkpoint. Stop any time with Ctrl+C.
REM Do NOT run anything else on the GPU while this runs.

set W=C:/Research/retfound_q2l/weights/RETFound_mae_meh.pth

REM --- 1. pooled-head baselines, all three seeds (decide the paper framing) ---
call :run p0 42 exp_p0_wm_s42
call :run p1 42 exp_p1_wm_s42
call :run p0 52 exp_p0_wm_s52
call :run p0 62 exp_p0_wm_s62
call :run p1 52 exp_p1_wm_s52
call :run p1 62 exp_p1_wm_s62
REM --- 2. specialists, two more seeds (seed 42 already exists) ---
call :run a 52 exp_a_cfp_wm_s52
call :run b 52 exp_b_uwf_wm_s52
call :run a 62 exp_a_cfp_wm_s62
call :run b 62 exp_b_uwf_wm_s62
REM --- 4. optional: two more seeds for J0 and J1 ---
call :run j0 72 exp_j0_wm_s72
call :run j1 72 exp_j1_wm_s72
call :run j0 82 exp_j0_wm_s82
call :run j1 82 exp_j1_wm_s82
echo.
echo ALL PHASE-2 RUNS FINISHED
goto :eof

:run
if exist outputs\%3\predictions.npz (
    echo Skipping %1 seed %2: already done
    goto :eof
)
echo.
echo ===== %1 seed %2 started %date% %time% =====
if not exist outputs\%3\results.json (
    python train.py --experiment %1 --mix-within-modality --train-seed %2 --project-root . --backbone-weights %W% --num-workers 4
)
if not exist outputs\%3\results.json (
    echo !!!!! %1 seed %2 did not produce outputs\%3\results.json - check the folder name and the log
    goto :eof
)
python save_predictions.py --experiment %1 --mix-within-modality --train-seed %2 --backbone-weights %W%
echo ===== %1 seed %2 finished %date% %time% =====
goto :eof
