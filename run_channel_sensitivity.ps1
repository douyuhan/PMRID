# Detached-process launcher (same pattern as run_comboB_training.ps1/run_channelscale_training.ps1)
# for the per-layer, zero-training channel-width sensitivity analysis
# (light_and_ai_vp.md "减通道数：从一刀切倍率到逐层敏感度分析", PMRID_arch_mod.md 第26节) --
# a long-running (multi-hour, dominated by dataset/benchmark's 39-sample full tiled inference
# repeated across 7 dims x 4 keep-fractions) diagnostic sweep, not a training run, but still
# too long for Bash run_in_background to reliably survive (same lesson as every multi-hour
# training run in this project -- confirmed again here when a first attempt via Bash
# run_in_background was killed with no surviving process or output file).
#
# channel_sensitivity_pytorch.py writes its CSV incrementally (one row per evaluation,
# flushed immediately), so even if this detached process itself gets interrupted, whatever
# rows it already computed are safely on disk -- same safety margin as training's
# every-epoch checkpoint saves.

$ProjectDir = "C:\Users\douyuhan\Desktop\work\AIDenoise_research\PMRID"
$OutCsv = "C:\Users\douyuhan\AppData\Local\Temp\claude\C--Users-douyuhan-Desktop-work-AIDenoise-research-PMRID\a32637cd-c6f2-4b20-82f0-72b0c2fff6ab\scratchpad\channel_sensitivity_full.csv"
$LogFile = "models\channel_sensitivity_stdout.log"

Set-Location $ProjectDir

$condaArgs = @(
    'run', '-n', 'AIISP_init', 'python', 'channel_sensitivity_pytorch.py',
    'models/checkpoints_comboB/epoch_best_186.ckp',
    '--benchmark', 'dataset/test/meta_info.json', 'dataset/benchmark/benchmark.json',
    '--dims', 'enc2_out', 'enc2_mid', 'enc3_out', 'enc3_mid', 'dec1_out', 'dec2_out', 'dec3_out',
    '--keep-fractions', '0.875', '0.75', '0.625', '0.5',
    '--out-csv', $OutCsv
)

Start-Process -FilePath 'conda' -ArgumentList $condaArgs `
    -WorkingDirectory $ProjectDir `
    -RedirectStandardOutput $LogFile `
    -RedirectStandardError "$LogFile.err" `
    -WindowStyle Hidden

Write-Host "Launched detached channel-sensitivity sweep, logging to $LogFile, CSV at $OutCsv"
