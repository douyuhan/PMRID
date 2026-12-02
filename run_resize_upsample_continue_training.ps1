# Detached-process launcher (same pattern as the other run_*.ps1 scripts) continuing the
# --unfreeze-downstream fine-tune from epoch_99.ckp (not restarting from the pretrained
# checkpoint) -- epoch_99 already has the best loss AND the smallest B-channel bias seen
# so far (per PMRID_arch_mod.md 方案A), so there's no reason to discard that progress.
# This run also logs epoch_history.csv (epoch, mean_loss, bias_R/Gr/Gb/B) every epoch --
# note epochs 0-99 from the prior run predate this logging and aren't backfilled into it.

$ProjectDir = "C:\Users\douyuhan\Desktop\work\AIDenoise_research\PMRID"
$CkpDir = "models\checkpoints_resize_upsample_unfrozen"
$LogFile = "models\checkpoints_resize_upsample_unfrozen_continue_stdout.log"

Set-Location $ProjectDir

$condaArgs = @(
    'run', '-n', 'AIISP_init', 'python', 'train_resize_upsample_pytorch.py',
    '--data-dir', 'dataset/SID_Sony_raw',
    '--resume-ckp', 'models/checkpoints_resize_upsample_unfrozen/epoch_99.ckp',
    '--start-epoch', '100',
    '--batch-size', '4',
    '--learning-rate', '1e-4',
    '--unfreeze-downstream',
    '--resume-best-loss', '0.7559',
    '--resume-best-epoch', '92',
    '--num-epoch', '200',
    '--ckp-dir', $CkpDir
)

Start-Process -FilePath 'conda' -ArgumentList $condaArgs `
    -WorkingDirectory $ProjectDir `
    -RedirectStandardOutput $LogFile `
    -RedirectStandardError "$LogFile.err" `
    -WindowStyle Hidden

Write-Host "Launched detached training process, logging to $LogFile"
