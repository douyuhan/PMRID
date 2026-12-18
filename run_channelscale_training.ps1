# Detached-process launcher (same pattern as run_comboB_training.ps1/run_blockdrop_training.ps1)
# for the "减通道数" (channel-width reduction) probe.
#
# UPDATED (PMRID_arch_mod.md 第28节"方案1"): the first attempt here used a single blanket
# --channel-scale 0.75 applied to every affected dim -- real training showed an unacceptable
# PSNR cost (第26节), traced by a per-layer zero-training sensitivity analysis (第28节) to only
# enc3_out/enc3_mid/dec1_out actually tolerating a cut; enc2_out/enc2_mid/dec2_out/dec3_out are
# genuinely sensitive and must stay at their original width. This script now runs that
# non-uniform combination via --channel-scale-overrides (see train_channelscale_pytorch.py's
# own default, which matches) instead of a uniform --channel-scale, and writes to a NEW
# checkpoint directory (models/checkpoints_channelscale_partial) distinct from the earlier
# uniform-0.75x run's models/checkpoints_channelscale/ -- this is a different architecture, not
# a continuation of that run.
#
# warm-started from the current best Combo B checkpoint
# (models/checkpoints_comboB/epoch_best_186.ckp). Full network trains together (nothing
# frozen). Uses train_channelscale_pytorch.py (same dedicated script as before, just with its
# non-uniform defaults -- train_pytorch.py itself is NOT modified) for every-epoch checkpoints,
# auto-updating best-checkpoint tracking, and epoch_history.csv (mean_loss + R/Gr/Gb/B bias).
#
# Launched via Start-Process (detached, survives independently of whatever process/session
# started it) -- same reason as the earlier launchers: a Bash run_in_background job was
# unreliable for a multi-hour run.

$ProjectDir = "C:\Users\douyuhan\Desktop\work\AIDenoise_research\PMRID"
$CkpDir = "models\checkpoints_channelscale_partial"
$LogFile = "models\checkpoints_channelscale_partial_stdout.log"

Set-Location $ProjectDir

$condaArgs = @(
    'run', '-n', 'AIISP_init', 'python', 'train_channelscale_pytorch.py',
    '--data-dir', 'dataset/SID_Sony_raw',
    '--init-ckp', 'models/checkpoints_comboB/epoch_best_186.ckp',
    '--encoder-kernel-size', '3',
    '--encoder-num-blocks', '2', '2', '1', '1',
    '--disable-decode-conv', 'dec1',
    '--channel-scale', '1.0',
    '--channel-scale-overrides', 'enc3_out=0.5', 'enc3_mid=0.5', 'dec1_out=0.5',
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
