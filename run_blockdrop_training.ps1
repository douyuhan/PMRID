# Detached-process launcher (same pattern as run_dw3x3_training.ps1) for the encoder
# block-count reduction probe: enc3/enc4 truncated from 4 blocks each to 2
# (models/net_torch.py::drop_encoder_blocks), warm-started from the current best
# encoder-depthwise-3x3 checkpoint (models/checkpoints_resize_dw3x3/epoch_best_182.ckp).
# Full network trains together (nothing frozen). Uses train_blockdrop_pytorch.py (a new
# dedicated script, same convention as train_dw3x3_pytorch.py/train_resize_upsample_pytorch.py
# -- train_pytorch.py itself is NOT modified) for every-epoch checkpoints, auto-updating
# best-checkpoint tracking, and epoch_history.csv (mean_loss + R/Gr/Gb/B bias).
#
# Launched via Start-Process (detached, survives independently of whatever process/session
# started it) -- same reason as run_dw3x3_training.ps1: a Bash run_in_background job was
# unreliable for a multi-hour run.

$ProjectDir = "C:\Users\douyuhan\Desktop\work\AIDenoise_research\PMRID"
$CkpDir = "models\checkpoints_resize_blockdrop"
$LogFile = "models\checkpoints_resize_blockdrop_stdout.log"

Set-Location $ProjectDir

$condaArgs = @(
    'run', '-n', 'AIISP_init', 'python', 'train_blockdrop_pytorch.py',
    '--data-dir', 'dataset/SID_Sony_raw',
    '--init-ckp', 'models/checkpoints_resize_dw3x3/epoch_best_182.ckp',
    '--encoder-kernel-size', '3',
    '--encoder-num-blocks', '2', '2', '2', '2',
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
