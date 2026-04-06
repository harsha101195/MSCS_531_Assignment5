import numpy as np
import time

N = 10_000_000

# Scalar version
a = list(range(N))
b = list(range(N))

start = time.time()
c = [a[i] + b[i] for i in range(N)]
scalar_time = time.time() - start

# Vectorized version
a_np = np.array(a)
b_np = np.array(b)

start = time.time()
c_np = a_np + b_np
vector_time = time.time() - start

print("Scalar time:", scalar_time)
print("Vector time:", vector_time)
