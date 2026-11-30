# Self-contained launcher for the 200-epoch ResizeUpsample fine-tune, run as a fully
# detached OS process (not tracked by the Claude Code session's own background-task
# mechanism) -- that mechanism was observed killing the previous (100-epoch) run partway
# through for an unknown reason, not user action or machine sleep. Same precedent as
# run_jdd_training_loop.ps1 (see CLAUDE.md's JDD section).

$ProjectDir = "C:\Users\douyuhan\Desktop\work\AIDenoise_research\PMRID"
$CkpDir = "models\checkpoints_resize_upsample_200ep"
$LogFile = "models\checkpoints_resize_upsample_200ep_stdout.log"

Set-Location $ProjectDir

$condaArgs = @(
    'run', '-n', 'AIISP_init', 'python', 'train_resize_upsample_pytorch.py',
    '--data-dir', 'dataset/SID_Sony_raw',
    '--init-ckp', 'models/torch_pretrained.ckp',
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
