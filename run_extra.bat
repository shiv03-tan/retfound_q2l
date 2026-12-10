@echo off
REM Extra experiments, in priority order (final protocol, within-modality mixing).
REM First run once:  python patch_extra_experiments.py
REM Then run from C:\Research\retfound_q2l in the (mmrdr) environment:   run_extra.bat
REM Safe to rerun after a restart: finished runs are skipped and an
REM interrupted run resumes from its checkpoint. Stop any time with Ctrl+C.
REM Do NOT run anything else on the GPU while this runs.

set W=C:/Research/retfound_q2l/weights/RETFound_mae_meh.pth

REM --- 1. CMQC under the final protocol (about 3.3 days) ---
call :run d 42 exp_d_cmqc_wm_s42 %W%
call :run d 52 exp_d_cmqc_wm_s52 %W%
call :run d 62 exp_d_cmqc_wm_s62 %W%

REM --- 1b. pooled-head specialists: CFP-only and UWF-only pooled heads (about 3.5 days) ---
for %%S in (42 52 62) do (
    call :run a_pool %%S exp_a_cfp_pool_wm_s%%S %W%
    call :run b_pool %%S exp_b_uwf_pool_wm_s%%S %W%
)

REM --- 1c. retrain A and B at seed 42 under the final protocol (new folders, ~1 day) ---
call :run a 42 exp_a_cfp_wm_s42 %W%
call :run b 42 exp_b_uwf_wm_s42 %W%

REM --- 1d. CMQC offset interventions (no training, about 30-45 min) ---
if not exist outputs\cmqc_offset\exp_d_cmqc_wm_s62.npz (
    python cmqc_offset_test.py --seeds 42 52 62 --backbone-weights %W%
)

REM --- 1e. external evaluations of the retrained A and B at seed 42 (no training, about 30 min) ---
if not exist outputs\exp_a_cfp_wm_s42\fgadr_predictions.npz (
    python fgadr_external_eval.py --fgadr C:/Datasets/FGADR --backbone-weights %W% --experiments exp_a_cfp_wm_s42 exp_d_cmqc_wm_s42 exp_d_cmqc_wm_s52 exp_d_cmqc_wm_s62
)
if not exist outputs\uwf_external\done_b_s42.txt (
    python uwf_external_eval.py --data "C:/Datasets/Ultra-wide-field (SLO) fundus image dataset for intelligent diabetic retinopathy system/Ultra-wide-field (SLO) fundus image dataset for intelligent diabetic retinopathy system/diabetic retinopathy" --backbone-weights %W% --experiments b --seeds 42 && echo done> outputs\uwf_external\done_b_s42.txt
)

REM --- 2. two extra seeds (72, 82) for the key comparison: J0, CMQC (D), then P0 (about 6-7 days) ---
for %%S in (72 82) do (
    call :run j0 %%S exp_j0_wm_s%%S %W%
    call :run d %%S exp_d_cmqc_wm_s%%S %W%
)
for %%S in (72 82) do (
    call :run p0 %%S exp_p0_wm_s%%S %W%
)

REM --- 3. preprocessing sensitivity, seed 42 only: pad to square instead of direct resize (about 4 days) ---
call :run p0_pad 42 exp_p0_pad_wm_s42 %W%
call :run d_pad 42 exp_d_cmqc_pad_wm_s42 %W%
call :run a_pad 42 exp_a_cfp_pad_wm_s42 %W%
call :run b_pad 42 exp_b_uwf_pad_wm_s42 %W%

REM ImageNet-MAE initialization runs are deferred to revision (not run).

echo.
echo ALL EXTRA RUNS FINISHED
goto :eof

:run
if exist outputs\%3\predictions.npz (
    echo Skipping %1 seed %2: already done
    goto :eof
)
echo.
echo ===== %1 seed %2 started %date% %time% =====
if not exist outputs\%3\results.json (
    python train.py --experiment %1 --mix-within-modality --train-seed %2 --project-root . --backbone-weights %4 --num-workers 4
)
if not exist outputs\%3\results.json (
    echo !!!!! %1 seed %2 did not produce outputs\%3\results.json - check the folder name and the log
    goto :eof
)
python save_predictions.py --experiment %1 --mix-within-modality --train-seed %2 --backbone-weights %4
echo ===== %1 seed %2 finished %date% %time% =====
goto :eof
