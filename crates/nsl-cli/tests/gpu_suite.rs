#![allow(dead_code, unused_imports, unused_variables, clippy::all)]
#![cfg(feature = "cuda")]

#[path = "gpu_suite/ccr_compress_saved_lse_gpu_gate.rs"]
mod ccr_compress_saved_lse_gpu_gate;
#[path = "gpu_suite/deterministic_gpu_reduction_tape_gate.rs"]
mod deterministic_gpu_reduction_tape_gate;
#[path = "gpu_suite/element_write_gpu_gate.rs"]
mod element_write_gpu_gate;
#[path = "gpu_suite/fused_kl_ce_gpu_gate.rs"]
mod fused_kl_ce_gpu_gate;
#[path = "gpu_suite/gpu_tape_activation_backward_gate.rs"]
mod gpu_tape_activation_backward_gate;
#[path = "gpu_suite/gpu_tape_max_gather_backward_gate.rs"]
mod gpu_tape_max_gather_backward_gate;
#[path = "gpu_suite/linear_3d_gpu_gate.rs"]
mod linear_3d_gpu_gate;
#[path = "gpu_suite/mem_accounting_gpu_gate.rs"]
mod mem_accounting_gpu_gate;
#[path = "gpu_suite/pretrain_loss_decrease_gpu_e2e.rs"]
mod pretrain_loss_decrease_gpu_e2e;
#[path = "gpu_suite/step_boundary_drain_gpu_gate.rs"]
mod step_boundary_drain_gpu_gate;
#[path = "gpu_suite/zero_grad_accum_gpu_e2e.rs"]
mod zero_grad_accum_gpu_e2e;
