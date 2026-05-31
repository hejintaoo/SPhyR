param(
    [int]$Epochs = 16,
    [string]$InitCheckpoint = "runs/hybrid_2d3d/final/multiport_soft_hotspot_anchor_20260520/stage2_soft_hotspot_fieldviews_anchor_r1/checkpoints/model_best.pt",
    [string]$RunName = "stage2_strong_port_material_r1_w0",
    [int]$NumWorkers = 0,
    [int]$EvalNumWorkers = 0,
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"
$env:PYTHONUNBUFFERED = "1"

$Stamp = Get-Date -Format "yyyyMMdd_HHmmss"
$RunRoot = "runs\hybrid_2d3d\final\multiport_strong_port_material_20260520"
$LogPrefix = "train_multiport_strong_port_material_${Stamp}"
$Stdout = "${LogPrefix}.stdout.log"
$Stderr = "${LogPrefix}.stderr.log"
$PidFile = "${LogPrefix}.pid.txt"

if ($DryRun) {
  $Epochs = 1
}

$ArgsList = @(
  "-u",
  "train_2d3d_hybrid.py",
  "--dataset_3d_dir", "dataset_le32_diff_si_link",
  "--dataset_3d_index", "dataset_le32_diff_si_link/index.pt",
  "--split_manifest", "dataset_le32_diff_si_link/split_manifest.json",
  "--field_label_registry", "dataset_le32_diff_si_link/field_label_registry_ref10GHz_v3.json",
  "--field_label_normalization", "group",
  "--dataset_2d_dir", "LocalCell_v1_pilot",
  "--runs_root", $RunRoot,
  "--run_name", $RunName,
  "--prediction_task", "joint",
  "--init_checkpoint", $InitCheckpoint,
  "--epochs", "$Epochs",
  "--prior_epochs", "0",
  "--batch_size", "1",
  "--prior_batch_size", "8",
  "--num_workers", "$NumWorkers",
  "--eval_num_workers", "$EvalNumWorkers",
  "--prefetch_factor", "2",
  "--lr", "0.000045",
  "--weight_decay", "0.0",
  "--lambda_s", "0.20",
  "--lambda_direct_s", "0.0",
  "--lambda_field", "70.0",
  "--lambda_field_mag", "1.25",
  "--lambda_field_grad", "0.85",
  "--lambda_field_corr", "0.45",
  "--lambda_field_laplacian", "0.45",
  "--lambda_field_highpass", "0.55",
  "--lambda_field_spectral", "0.10",
  "--lambda_field_energy", "0.18",
  "--lambda_field_inactive_layer", "0.9",
  "--field_inactive_layer_threshold", "0.05",
  "--field_inactive_h_weight", "0.25",
  "--lambda_field_hotspot", "5.0",
  "--lambda_field_hotspot_topk", "3.0",
  "--lambda_field_soft_hotspot_iou", "5.0",
  "--lambda_field_false_bright", "1.5",
  "--hotspot_top_fraction", "0.12",
  "--hotspot_weight_boost", "9.0",
  "--hotspot_false_positive_weight", "0.25",
  "--hotspot_false_positive_margin", "0.04",
  "--hotspot_soft_power", "1.25",
  "--lambda_boundary", "0.12",
  "--boundary_amplitude_mode", "normalized",
  "--boundary_hy_weight", "0.5",
  "--lambda_port_drive", "0.025",
  "--port_drive_amplitude_mode", "rms_match",
  "--port_drive_hy_weight", "0.35",
  "--lambda_port_power", "0.08",
  "--port_power_amplitude_mode", "normalized",
  "--port_power_sign_weight", "0.35",
  "--lambda_source_energy_floor", "0.02",
  "--source_energy_floor", "0.025",
  "--lambda_source_energy_match", "0.02",
  "--lambda_metal_boundary", "0.004",
  "--lambda_field_helmholtz", "0.008",
  "--lambda_layer_flux_continuity", "0.012",
  "--layer_flux_scale_floor", "0.05",
  "--lambda_te_curl", "0.003",
  "--maxwell_start_epoch", "1",
  "--maxwell_warmup_epochs", "3",
  "--port_drive_warmup_epochs", "2",
  "--source_energy_match_warmup_epochs", "2",
  "--lambda_field_calibration", "0.002",
  "--lambda_field_local_calibration", "0.002",
  "--lambda_field_local_smooth", "0.005",
  "--lambda_prior", "0.01",
  "--lambda_smooth", "0.002",
  "--lambda_roi_outside", "0.01",
  "--lambda_source_focus", "0.014",
  "--lambda_metal_e_suppression", "0.003",
  "--lambda_roi_smooth", "0.005",
  "--lambda_port_proxy", "0.003",
  "--lambda_field_to_s", "0.015",
  "--field_to_s_mag_weight", "0.35",
  "--field_to_s_incident_weight", "0.30",
  "--field_to_s_scale_weight", "0.02",
  "--field_to_s_field_source", "pre_geometry",
  "--s_readout_source", "field",
  "--field_s_blend", "1.0",
  "--s_closure_pseudo_excitation", "cyclic",
  "--stage2_boundary_mode", "hybrid",
  "--stage2_freq_propagation",
  "--stage2_complex_calibration",
  "--stage2_local_complex_calibration",
  "--stage2_local_calibration_resolution", "16",
  "--token_dim", "96",
  "--transformer_heads", "4",
  "--transformer_layers", "4",
  "--hidden_dim", "256",
  "--freq_embed_dim", "64",
  "--prior_width", "48",
  "--prior_modes", "16",
  "--prior_cond_dim", "7",
  "--prior_output_activation", "identity",
  "--no_field_gain_head",
  "--field_gain_normalize_shape",
  "--dropout", "0.0",
  "--layer_chunk_size", "32",
  "--seed", "42",
  "--device", "cuda",
  "--best_metric", "val_field_closure_score",
  "--best_joint_field_weight", "0.35",
  "--milestone_epochs", "1,2,4,6,8,10,12,14,16,18,20",
  "--disable_amp",
  "--disable_tqdm",
  "--vis_every", "2",
  "--plot_every", "1",
  "--log_every_steps", "50",
  "--skip_port_metrics",
  "--expand_field_label_views",
  "--eval_field_label_views",
  "--field_view_s_loss_weight", "0.0",
  "--field_view_repeat_factor", "1",
  "--anchor_replay_steps_per_epoch", "256",
  "--anchor_replay_batch_size", "1",
  "--anchor_replay_repeat_factor", "3",
  "--anchor_replay_lambda_field", "115.0",
  "--anchor_replay_lambda_field_mag", "1.25",
  "--anchor_replay_lambda_field_grad", "0.45",
  "--anchor_replay_lambda_field_corr", "0.18",
  "--anchor_replay_lambda_field_laplacian", "0.20",
  "--anchor_replay_lambda_field_highpass", "0.30",
  "--anchor_replay_lambda_field_spectral", "0.08",
  "--anchor_replay_lambda_field_energy", "0.40",
  "--anchor_replay_lambda_field_inactive_layer", "1.25",
  "--anchor_replay_lambda_field_hotspot", "2.0",
  "--anchor_replay_lambda_field_hotspot_topk", "1.75",
  "--anchor_replay_lambda_field_soft_hotspot_iou", "5.0",
  "--anchor_replay_lambda_field_false_bright", "2.5",
  "--no_resume_if_exists"
)

if ($DryRun) {
  $ArgsList += @(
    "--dry_run",
    "--max_train_batches", "1",
    "--max_val_batches", "1",
    "--max_labeled_eval_batches", "1",
    "--max_test_batches", "1",
    "--max_port_metric_batches", "1",
    "--anchor_replay_steps_per_epoch", "1",
    "--vis_every", "0",
    "--plot_every", "0",
    "--log_every_steps", "1"
  )
}

Write-Host "[start] $RunRoot\$RunName"
Write-Host "[init] $InitCheckpoint"
Write-Host "[stdout] $Stdout"
Write-Host "[stderr] $Stderr"

if ($DryRun) {
  & python @ArgsList > $Stdout 2> $Stderr
  $Code = $LASTEXITCODE
  $Code | Set-Content -Path "${LogPrefix}.exitcode.txt"
  Write-Host "[dry-run exit] $Code"
  if ($Code -ne 0) {
    throw "dry-run failed; see $Stdout and $Stderr"
  }
} else {
  $Proc = Start-Process -FilePath "python" -ArgumentList $ArgsList -WorkingDirectory $PSScriptRoot -RedirectStandardOutput $Stdout -RedirectStandardError $Stderr -WindowStyle Hidden -PassThru
  $Proc.Id | Set-Content -Path $PidFile
  Write-Host "[pid] $($Proc.Id)"
}
