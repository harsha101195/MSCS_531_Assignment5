import numpy as np
import time

size = 5_000_000
a = np.random.rand(size)
b = np.random.rand(size)

# Scalar version
start = time.time()
c_scalar = np.empty_like(a)
for i in range(size):
    c_scalar[i] = a[i] * b[i]
scalar_time = time.time() - start
print(f"Scalar time: {scalar_time:.6f}")

# SIMD version
start = time.time()
c_simd = np.multiply(a, b)
simd_time = time.time() - start
print(f"SIMD time: {simd_time:.6f}")
