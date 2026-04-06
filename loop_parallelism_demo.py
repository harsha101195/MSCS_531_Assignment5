import numpy as np
import time
from multiprocessing import Pool, cpu_count

# Workload
def compute(x):
    return x * x + 2 * x

def sequential(data):
    return [compute(x) for x in data]

def parallel(data):
    with Pool(cpu_count()) as p:
        return p.map(compute, data)

def vectorized(data):
    arr = np.array(data)
    return arr * arr + 2 * arr

def main():
    data = list(range(2_000_000))

    # Sequential
    start = time.time()
    sequential(data)
    print(f"Sequential time: {time.time() - start:.6f}")

    # Parallel (loop-level parallelism)
    start = time.time()
    parallel(data)
    print(f"Parallel time: {time.time() - start:.6f}")

    # Vectorized (DLP)
    start = time.time()
    vectorized(data)
    print(f"Vectorized time (DLP): {time.time() - start:.6f}")

if __name__ == "__main__":
    main()
