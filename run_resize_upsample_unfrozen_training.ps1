# Detached-process launcher (same pattern as run_resize_upsample_200ep_training.ps1) for
# the widened-unfreeze ResizeUpsample fine-tune: dec2/dec3/dec4.decode_conv + out0/out1
# unfrozen alongside the 4 upsample.conv modules, per PMRID_arch_mod.md 第16节.

$ProjectDir = "C:\Users\douyuhan\Desktop\work\AIDenoise_research\PMRID"
$CkpDir = "models\checkpoints_resize_upsample_unfrozen"
$LogFile = "models\checkpoints_resize_upsample_unfrozen_stdout.log"

Set-Location $ProjectDir

$condaArgs = @(
    'run', '-n', 'AIISP_init', 'python', 'train_resize_upsample_pytorch.py',
    '--data-dir', 'dataset/SID_Sony_raw',
    '--init-ckp', 'models/torch_pretrained.ckp',
    '--batch-size', '4',
    '--learning-rate', '1e-4',
    '--unfreeze-downstream',
    '--num-epoch', '100',
    '--ckp-dir', $CkpDir
)

Start-Process -FilePath 'conda' -ArgumentList $condaArgs `
    -WorkingDirectory $ProjectDir `
    -RedirectStandardOutput $LogFile `
    -RedirectStandardError "$LogFile.err" `
    -WindowStyle Hidden

Write-Host "Launched detached training process, logging to $LogFile"
