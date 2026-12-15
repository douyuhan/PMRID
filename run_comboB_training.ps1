# Detached-process launcher (same pattern as run_blockdrop_training.ps1/run_dw3x3_training.ps1)
# for the "Combo B" deep-redundancy probe identified by per-block ablation (PMRID_arch_mod.md
# 第24节) and confirmed worth testing by light/ai_vp's dummy structural-bypass cycle probe
# (light_and_ai_vp.md "逐 block 消融候选的 cycle 数探测", 2026-12-14): enc3/enc4 truncated from
# 2 blocks each down to 1 (models/net_torch.py::drop_encoder_blocks, [2,2,2,2]->[2,2,1,1]) plus
# dec1's decode_conv dropped entirely (models/net_torch.py::drop_decoder_decode_conv), warm-started
# from the current best block-drop checkpoint (models/checkpoints_resize_blockdrop/epoch_best_178.ckp).
# Full network trains together (nothing frozen). Uses train_comboB_pytorch.py (a new dedicated
# script, same convention as train_blockdrop_pytorch.py/train_dw3x3_pytorch.py/
# train_resize_upsample_pytorch.py -- train_pytorch.py itself is NOT modified) for every-epoch
# checkpoints, auto-updating best-checkpoint tracking, and epoch_history.csv (mean_loss +
# R/Gr/Gb/B bias).
#
# Launched via Start-Process (detached, survives independently of whatever process/session
# started it) -- same reason as the earlier launchers: a Bash run_in_background job was
# unreliable for a multi-hour run.

$ProjectDir = "C:\Users\douyuhan\Desktop\work\AIDenoise_research\PMRID"
$CkpDir = "models\checkpoints_comboB"
$LogFile = "models\checkpoints_comboB_stdout.log"

Set-Location $ProjectDir

$condaArgs = @(
    'run', '-n', 'AIISP_init', 'python', 'train_comboB_pytorch.py',
    '--data-dir', 'dataset/SID_Sony_raw',
    '--init-ckp', 'models/checkpoints_resize_blockdrop/epoch_best_178.ckp',
    '--encoder-kernel-size', '3',
    '--encoder-num-blocks', '2', '2', '1', '1',
    '--disable-decode-conv', 'dec1',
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
