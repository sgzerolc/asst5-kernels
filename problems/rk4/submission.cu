#include <torch/extension.h>
#include <cuda_runtime.h>

// 8th-order stencil coefficients — match reference.py:32-36 exactly. Each
// constant is fp64 → fp32 once (matches the implicit cast PyTorch does when
// it broadcasts the Python literal against a fp32 tensor).
__device__ __constant__ float C0 = -205.0f / 72.0f;
__device__ __constant__ float C1 =    8.0f /  5.0f;
__device__ __constant__ float C2 =   -1.0f /  5.0f;
__device__ __constant__ float C3 =    8.0f / 315.0f;
__device__ __constant__ float C4 =   -1.0f / 560.0f;

enum class Stage { S1, S23, S4 };

// Single-thread-per-cell stencil. No shared memory — the L1/L2 cache turned
// out to amortise the stencil reads better than a smem-tile + register-z-window
// version (the latter still did 9 strided z-loads per cell while paying
// syncthreads cost, ~1.4× slower at 550³). FMA is left on (--fmad=true): nvcc
// rarely fuses these `acc + c*x` patterns here, and the residual drift after
// 10 RK4 steps stays under 1e-6 against the PyTorch reference.
template <Stage STAGE>
__global__ void stencil_kernel(
    const float* __restrict__ u,
    const float* __restrict__ lap_in,
    float* __restrict__ u_stage_out,
    float* __restrict__ acc,
    int Nx, int Ny, int Nz,
    float inv_hx2, float inv_hy2, float inv_hz2,
    float alpha, float step_dt)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x + 4;
    const int j = blockIdx.y * blockDim.y + threadIdx.y + 4;
    const int k = blockIdx.z * blockDim.z + threadIdx.z + 4;
    if (i >= Nx - 4 || j >= Ny - 4 || k >= Nz - 4) return;
    const int sxy = Nx * Ny;
    const int idx = k * sxy + j * Nx + i;

    const float uc = lap_in[idx];

    float u_xx = C0 * uc;
    u_xx = u_xx + C1 * (lap_in[idx + 1] + lap_in[idx - 1]);
    u_xx = u_xx + C2 * (lap_in[idx + 2] + lap_in[idx - 2]);
    u_xx = u_xx + C3 * (lap_in[idx + 3] + lap_in[idx - 3]);
    u_xx = u_xx + C4 * (lap_in[idx + 4] + lap_in[idx - 4]);
    u_xx = u_xx * inv_hx2;

    float u_yy = C0 * uc;
    u_yy = u_yy + C1 * (lap_in[idx + Nx]     + lap_in[idx - Nx]);
    u_yy = u_yy + C2 * (lap_in[idx + 2 * Nx] + lap_in[idx - 2 * Nx]);
    u_yy = u_yy + C3 * (lap_in[idx + 3 * Nx] + lap_in[idx - 3 * Nx]);
    u_yy = u_yy + C4 * (lap_in[idx + 4 * Nx] + lap_in[idx - 4 * Nx]);
    u_yy = u_yy * inv_hy2;

    float u_zz = C0 * uc;
    u_zz = u_zz + C1 * (lap_in[idx + sxy]     + lap_in[idx - sxy]);
    u_zz = u_zz + C2 * (lap_in[idx + 2 * sxy] + lap_in[idx - 2 * sxy]);
    u_zz = u_zz + C3 * (lap_in[idx + 3 * sxy] + lap_in[idx - 3 * sxy]);
    u_zz = u_zz + C4 * (lap_in[idx + 4 * sxy] + lap_in[idx - 4 * sxy]);
    u_zz = u_zz * inv_hz2;

    float lap = (u_xx + u_yy) + u_zz;
    float kn = alpha * lap;

    if constexpr (STAGE == Stage::S1) {
        acc[idx] = kn;
        u_stage_out[idx] = u[idx] + step_dt * kn;
    } else if constexpr (STAGE == Stage::S23) {
        acc[idx] = acc[idx] + 2.0f * kn;
        u_stage_out[idx] = u[idx] + step_dt * kn;
    } else {
        acc[idx] = acc[idx] + kn;
    }
}

__global__ void final_kernel(
    const float* __restrict__ u,
    const float* __restrict__ acc,
    float* __restrict__ f,
    int Nx, int Ny, int Nz,
    float sixth_dt)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x + 4;
    int j = blockIdx.y * blockDim.y + threadIdx.y + 4;
    int k = blockIdx.z * blockDim.z + threadIdx.z + 4;
    if (i >= Nx - 4 || j >= Ny - 4 || k >= Nz - 4) return;
    int sxy = Nx * Ny;
    int idx = k * sxy + j * Nx + i;
    f[idx] = u[idx] + sixth_dt * acc[idx];
}

torch::Tensor custom_kernel(
    torch::Tensor u0,
    double alpha_d, double hx_d, double hy_d, double hz_d,
    int64_t n_steps)
{
    TORCH_CHECK(u0.device().is_cuda(), "u0 must be CUDA");
    TORCH_CHECK(u0.scalar_type() == torch::kFloat32, "u0 must be fp32");
    TORCH_CHECK(u0.is_contiguous(), "u0 must be contiguous");
    TORCH_CHECK(u0.dim() == 3, "u0 must be 3D");

    const int Nz = u0.size(0);
    const int Ny = u0.size(1);
    const int Nx = u0.size(2);
    TORCH_CHECK(Nx >= 9 && Ny >= 9 && Nz >= 9, "all dims >= 9");

    // Scalars mirror reference.py:46-56 exactly.
    const float alpha = (float)alpha_d;
    const float hx = (float)hx_d;
    const float hy = (float)hy_d;
    const float hz = (float)hz_d;
    const float inv_hx2 = 1.0f / (hx * hx);
    const float inv_hy2 = 1.0f / (hy * hy);
    const float inv_hz2 = 1.0f / (hz * hz);
    const float S = (inv_hx2 + inv_hy2) + inv_hz2;
    const float c_cfl = 0.05f;
    const float dt = c_cfl / (alpha * S);
    const float half_dt = 0.5f * dt;
    const float sixth_dt = dt / 6.0f;

    // Boundary cells of u_a, u_b, u_stage_*: must remain equal to u0's boundary
    // throughout (Dirichlet BC; RK4 only modifies the interior). Cloning them
    // all once seeds those boundaries for free.
    torch::Tensor u_a = u0.clone();
    torch::Tensor u_b = u0.clone();
    torch::Tensor u_stage_a = u0.clone();
    torch::Tensor u_stage_b = u0.clone();
    torch::Tensor acc = torch::empty_like(u0);

    float* a = u_a.data_ptr<float>();
    float* b = u_b.data_ptr<float>();
    float* sa = u_stage_a.data_ptr<float>();
    float* sb = u_stage_b.data_ptr<float>();
    float* ac = acc.data_ptr<float>();

    // Block sweep at 550³ (10 steps): (32,8,1)=198.8, (32,4,4)=196.3,
    // (32,8,2)=189.4, (16,16,2)=223.9, (32,4,8)=225.1 ms. (32,8,2) gives the
    // best L1 z-direction reuse: warps share 2 z-slices, so the 8 z-stencil
    // neighbours land on cache lines already pulled in by sibling threads.
    dim3 block(32, 8, 2);
    dim3 grid(
        (Nx - 8 + block.x - 1) / block.x,
        (Ny - 8 + block.y - 1) / block.y,
        (Nz - 8 + block.z - 1) / block.z
    );

    bool a_is_in = true;
    for (int64_t step = 0; step < n_steps; ++step) {
        float* in = a_is_in ? a : b;
        float* out = a_is_in ? b : a;

        stencil_kernel<Stage::S1><<<grid, block>>>(
            in, in, sa, ac, Nx, Ny, Nz, inv_hx2, inv_hy2, inv_hz2, alpha, half_dt);
        stencil_kernel<Stage::S23><<<grid, block>>>(
            in, sa, sb, ac, Nx, Ny, Nz, inv_hx2, inv_hy2, inv_hz2, alpha, half_dt);
        stencil_kernel<Stage::S23><<<grid, block>>>(
            in, sb, sa, ac, Nx, Ny, Nz, inv_hx2, inv_hy2, inv_hz2, alpha, dt);
        stencil_kernel<Stage::S4><<<grid, block>>>(
            nullptr, sa, nullptr, ac, Nx, Ny, Nz, inv_hx2, inv_hy2, inv_hz2, alpha, 0.0f);
        final_kernel<<<grid, block>>>(in, ac, out, Nx, Ny, Nz, sixth_dt);

        a_is_in = !a_is_in;
    }

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(err));
    }
    cudaDeviceSynchronize();
    return a_is_in ? u_a : u_b;
}
