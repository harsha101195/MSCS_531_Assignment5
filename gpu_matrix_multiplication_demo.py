import time
import numpy as np
import cupy as cp

# CPU arrays
N = 2000
A_cpu = np.random.rand(N, N).astype(np.float32)
B_cpu = np.random.rand(N, N).astype(np.float32)

# CPU timing
start = time.time()
C_cpu = np.dot(A_cpu, B_cpu)
cpu_time = time.time() - start
print(f"CPU time: {cpu_time:.4f} sec")

# GPU version
A_gpu = cp.asarray(A_cpu)
B_gpu = cp.asarray(B_cpu)

# warm-up
cp.dot(A_gpu, B_gpu)
cp.cuda.Stream.null.synchronize()

# GPU timing
start = time.time()
C_gpu = cp.dot(A_gpu, B_gpu)
cp.cuda.Stream.null.synchronize()
gpu_time = time.time() - start
print(f"GPU time: {gpu_time:.4f} sec")