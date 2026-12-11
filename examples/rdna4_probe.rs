//! Compile representative kernels for GFX1201 (RDNA4) and bisect KFD dispatch vs codegen.
use t0_gpu::t0::{Target, GFX1201Schedule};
use t0_gpu::t0::math;

fn main() -> Result<(), String> {
    let t = Target::GFX1201;
    let sched = GFX1201Schedule {};
    let k = math::elementwise_binary(&sched, math::BinaryOp::Add);
    let asm = k.to_assembly(t)?;
    println!("=== t0_add GFX1201 assembly ===\n{}", asm);
    let elf = k.compile(t)?;
    println!("elementwise_binary: OK {} bytes", elf.len());
    if std::env::args().any(|arg| arg == "--compile-only") {
        return Ok(());
    }

    #[cfg(feature = "rocm")]
    {
        use t0_gpu::kfd::{KfdDevice, GpuKernel, KernelLoadConfig};
        let hip_path = std::env::var("T0_HIP_PROBE_HSACO")
            .unwrap_or_else(|_| "/tmp/r4_hip.hsaco".into());
        let hip_hsaco = std::fs::read(&hip_path)
            .map_err(|e| format!("Read HIP reference {}: {} (see docs/HANDOFF_RDNA4_GFX1201.md)", hip_path, e))?;
        {
            println!("=== Testing known-good HIP gfx1201 hsaco via KFD ===");
            let device = KfdDevice::open()?;

            // Register VMFAULT event (KFD_IOC_EVENT_MEMORY = 8) to see any GPU page fault!
            #[repr(C)]
            #[derive(Default, Debug)]
            struct KfdCreateEventArgs {
                event_page_offset: u64,
                event_trigger_data: u32,
                event_type: u32,
                auto_reset: u32,
                node_id: u32,
                event_id: u32,
                event_slot_index: u32,
            }
            #[repr(C)]
            #[derive(Default, Debug, Clone, Copy)]
            struct KfdMemExc {
                not_present: u32,
                read_only: u32,
                no_execute: u32,
                imprecise: u32,
                va: u64,
                gpu_id: u32,
                error_type: u32,
                ext: u64,
                event_id: u32,
                pad: u32,
            }
            #[repr(C)]
            struct KfdWaitEventsArgs {
                events_ptr: u64,
                num_events: u32,
                wait_for_all: u32,
                timeout: u32,
                wait_result: u32,
            }
            extern "C" { fn syscall(number: i64, ...) -> i64; }
            let mut mem_ev = KfdCreateEventArgs {
                event_type: 8, // KFD_IOC_EVENT_MEMORY
                auto_reset: 1,
                ..Default::default()
            };
            let rc = unsafe { syscall(16, device.kfd_fd as i64, 0xC02C4B08u64 as i64, &mut mem_ev as *mut _ as i64) };
            println!("Created VMFAULT event: rc={} id={}", rc, mem_ev.event_id);

            let gk = GpuKernel::load(&device, &hip_hsaco, &KernelLoadConfig {
                workgroup_size: [64, 1, 1],
                lds_size: 0,
            })?;
            let out_buf = device.alloc_vram(4096)?;
            out_buf.zero();
            let ka = device.prepare_kernargs(&out_buf.gpu_addr().to_le_bytes())?;
            let queue = device.create_queue()?;
            println!("Submitting HIP hsaco...");
            queue.submit(&gk, [64, 1, 1], &ka);

            let mut ev_data = KfdMemExc { event_id: mem_ev.event_id, ..Default::default() };
            let mut wait_args = KfdWaitEventsArgs {
                events_ptr: &mut ev_data as *mut _ as u64,
                num_events: 1,
                wait_for_all: 0,
                timeout: 500, // 500ms
                wait_result: 0,
            };
            let wrc = unsafe { syscall(16, device.kfd_fd as i64, 0xC0204B0Cu64 as i64, &mut wait_args as *mut _ as i64) };
            println!("WAIT_EVENTS(VMFAULT): rc={} wait_result={} data={:x?}", wrc, wait_args.wait_result, ev_data);

            queue.wait_idle()?;
            let v1: f32 = out_buf.read_val(4);
            let v63: f32 = out_buf.read_val(63 * 4);
            for i in 0..64 {
                let actual: f32 = out_buf.read_val(i * 4);
                let expected = i as f32 * 2.0;
                if actual != expected {
                    return Err(format!("HIP output mismatch at {}: {} != {}", i, actual, expected));
                }
            }
            println!("HIP hsaco via KFD SUCCEEDED! out[1]={}, out[63]={}", v1, v63);

            // Validate T0 code generation only after the independent runtime probe passes.
            let t0_kernel = GpuKernel::load(&device, &elf, &KernelLoadConfig {
                workgroup_size: [64, 1, 1],
                lds_size: 0,
            })?;
            let a = device.alloc_vram(256 * 4)?;
            let b = device.alloc_vram(256 * 4)?;
            let out = device.alloc_vram(256 * 4)?;
            for i in 0..256 {
                a.write_val(i * 4, i as f32 * 0.25);
                b.write_val(i * 4, 3.0 - i as f32 * 0.5);
                out.write_val(i * 4, f32::NAN);
            }
            let mut args = Vec::new();
            for ptr in [a.gpu_addr(), b.gpu_addr(), out.gpu_addr()] {
                args.extend_from_slice(&ptr.to_le_bytes());
            }
            args.extend_from_slice(&0.0f32.to_le_bytes());
            args.extend_from_slice(&256u32.to_le_bytes());
            let args = device.prepare_kernargs(&args)?;
            queue.submit(&t0_kernel, [256, 1, 1], &args);
            queue.synchronize()?;
            for i in 0..256 {
                let actual: f32 = out.read_val(i * 4);
                let expected = 3.0 - i as f32 * 0.25;
                if actual != expected {
                    return Err(format!("T0 add mismatch at {}: {} != {}", i, actual, expected));
                }
            }
            println!("T0 GFX1201 add PASSED: all 256 outputs match across four workgroups");
        }
    }
    #[cfg(not(feature = "rocm"))]
    println!("GPU validation not run: rebuild with --features rocm");
    Ok(())
}
