//! Compile representative kernels for GFX1201 (RDNA4) and report LLVM assembly results.
use t0_gpu::t0::{Target, GFX1100Schedule};
use t0_gpu::t0::math;
use t0_gpu::t0::gemm_gen::{generate, GemmConfig};
use t0_gpu::t0::auto_select;

fn main() {
    let t = Target::GFX1201;
    let sched = GFX1100Schedule {};
    let r = math::elementwise_binary(&sched, math::BinaryOp::Add).compile(t);
    println!("elementwise_binary: {}", match &r { Ok(e) => format!("OK {} bytes", e.len()), Err(e) => format!("ERR {}", e.lines().take(6).collect::<Vec<_>>().join(" | ")) });
    let cfg: GemmConfig = auto_select(1024, 1024, 1024);
    let r = generate(&cfg).compile(t);
    println!("gemm {}: {}", cfg.name(), match &r { Ok(e) => format!("OK {} bytes", e.len()), Err(e) => format!("ERR {}", e.lines().take(8).collect::<Vec<_>>().join(" | ")) });
}
