// Independent HIP control for rdna4_probe: one pointer argument, 64 threads.
// Build commands are in docs/HANDOFF_RDNA4_GFX1201.md.
#include <hip/hip_runtime.h>
#include <cstdio>

extern "C" __global__ void rdna4_reference(float* output) {
    output[threadIdx.x] = threadIdx.x * 2.0f;
}

#define HIP_CHECK(call) do { \
    hipError_t status = (call); \
    if (status != hipSuccess) { \
        std::fprintf(stderr, "%s: %s\n", #call, hipGetErrorString(status)); \
        return 1; \
    } \
} while (0)

int main() {
    float* output = nullptr;
    HIP_CHECK(hipMalloc(&output, 64 * sizeof(float)));
    std::fprintf(stderr, "HIP allocation passed; launching reference kernel\n");
    rdna4_reference<<<1, 64>>>(output);
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipDeviceSynchronize());
    float actual[64];
    HIP_CHECK(hipMemcpy(actual, output, sizeof(actual), hipMemcpyDeviceToHost));
    HIP_CHECK(hipFree(output));
    for (int i = 0; i < 64; ++i) {
        if (actual[i] != i * 2.0f) {
            std::fprintf(stderr, "HIP mismatch at %d: %g != %g\n", i, actual[i], i * 2.0f);
            return 1;
        }
    }
    std::puts("HIP reference PASSED: all 64 outputs match");
    return 0;
}
