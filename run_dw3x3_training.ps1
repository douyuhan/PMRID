# Detached-process launcher (same pattern as run_resize_upsample_unfrozen_training.ps1) for
# the encoder depthwise 5x5->3x3 no-compensation probe: warm-started from the current
# production checkpoint (models/checkpoints_resize_upsample_unfrozen/epoch_best_235.ckp,
# ResizeUpsample decoder + 5x5 encoder), with the 24 encoder depthwise weights center-cropped
# to 3x3 (models/net_torch.py::crop_encoder_depthwise_weights). Full network trains together
# (nothing frozen) -- unlike the ResizeUpsample fine-tune, the encoder itself changed
# structurally here and has to relearn. Uses train_dw3x3_pytorch.py (a new dedicated script,
# same pattern as train_resize_upsample_pytorch.py -- train_pytorch.py itself is NOT modified
# for this per-epoch instrumentation, same convention as before) for every-epoch checkpoints,
# auto-updating best-checkpoint tracking, and epoch_history.csv (mean_loss + R/Gr/Gb/B bias).
#
# Launched via Start-Process (detached, survives independently of whatever process/session
# started it) after the previous attempt (started via a Bash run_in_background job instead)
# got killed partway through (last checkpoint epoch_50) with no diagnostic info in the log.

$ProjectDir = "C:\Users\douyuhan\Desktop\work\AIDenoise_research\PMRID"
$CkpDir = "models\checkpoints_resize_dw3x3"
$LogFile = "models\checkpoints_resize_dw3x3_stdout.log"

Set-Location $ProjectDir

$condaArgs = @(
    'run', '-n', 'AIISP_init', 'python', 'train_dw3x3_pytorch.py',
    '--data-dir', 'dataset/SID_Sony_raw',
    '--init-ckp', 'models/checkpoints_resize_upsample_unfrozen/epoch_best_235.ckp',
    '--encoder-kernel-size', '3',
    '--batch-size', '4',
    '--learning-rate', '1e-4',
    '--num-epoch', '200',
    '--ckp-dir', $CkpDir
)

Start-Process -FilePath 'conda' -ArgumentList $condaArgs `
    -WorkingDirectory $ProjectDir `
    -RedirectStandardOutput $LogFile `
    -RedirectStandardError "$LogFile.err" `
    -WindowStyle Hidden

Write-Host "Launched detached training process, logging to $LogFile"
