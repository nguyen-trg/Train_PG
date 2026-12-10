# B-Lite memory preflight

Decision: **BLOCKED**.
Real GPU measurements only. If not_run, no loss/VRAM/throughput values are estimated as measured results. Probes are full real Train records at per-task P50/P95/max, plus longest Validation forward-only; no synthetic tokens or truncation. Train probes run forward/backward/optimizer and prove nonzero finite adapter gradients plus parameter updates. Validation never takes an optimizer step. Probe model is discarded before training smoke.

{
  "status": "not_run"
}
