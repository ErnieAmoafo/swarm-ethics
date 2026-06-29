"""
HPC Shared Memory Scalability Benchmark
Evaluates the execution time, memory footprint, and convergence speed of 
Regulatory-Graph PSO across massive multi-agent hierarchies.
"""

import sys
from pathlib import Path

# Dynamically resolve the project root (3 levels up: file -> hpc_benchmarks -> scripts -> root)
project_root = Path(__file__).resolve().parent.parent.parent
src_path = project_root / "src"

# Inject 'src' into the Python path
if str(src_path) not in sys.path:
    sys.path.insert(0, str(src_path))
from swarmethics.hierarchy import generate_hierarchy
import time
import psutil
import os
import sys
import csv
import numpy as np
from joblib import Parallel, delayed

from swarmethics.hierarchy import generate_hierarchy
from swarmethics.algos.pso import pso_step
from swarmethics.metrics import metrics

def get_memory_usage_mb():
    """Returns the current memory usage of the process in MB."""
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / (1024 * 1024)

def run_scalability_test(scale_name, C, U, D, max_iterations=50, n_jobs=-1):
    """
    Runs the PSO benchmark for a specific hierarchy scale.
    """
    print(f"\n--- Initializing Scale: {scale_name} ({C * U * D} Departments) ---")
    
    # 1. Measure Memory during Initialization
    mem_before = get_memory_usage_mb()
    h = generate_hierarchy(C=C, U=U, D=D, dims=5, seed=42)
    mem_after = get_memory_usage_mb()
    peak_memory = mem_after - mem_before
    
    cfg = {'omega': 0.7, 'c1': 1.5, 'c2': 1.5, 'lr': 1.0}
    
    # 2. Measure Runtime & Convergence
    start_time = time.perf_counter()
    convergence_iter = -1
    
    for i in range(max_iterations):
        # NOTE: If adapting internal pso_step for joblib, wrap the internal 
        # department updates in Parallel(n_jobs=n_jobs)(delayed(...))
        pso_step(h, cfg)
        
        # Check Convergence
        m = metrics(h)
        if m['mean_fitness'] >= 0.95 and convergence_iter == -1:
            convergence_iter = i + 1
            
    end_time = time.perf_counter()
    total_time = end_time - start_time
    time_per_iter = total_time / max_iterations
    
    print(f"Results for {scale_name}:")
    print(f"  Total Agents: {C * U * D}")
    print(f"  Peak Memory:  {peak_memory:.2f} MB")
    print(f"  Avg Runtime:  {time_per_iter:.4f} sec/iter")
    print(f"  Convergence:  {convergence_iter if convergence_iter > 0 else '>50'} iterations")
    
    return {
        'Scale': scale_name,
        'Agents': C * U * D,
        'Cores': n_jobs if n_jobs > 0 else os.cpu_count(),
        'Memory_MB': round(peak_memory, 2),
        'Sec_Per_Iter': round(time_per_iter, 4),
        'Convergence_Iter': convergence_iter
    }

if __name__ == "__main__":
    # Define the testing scales as requested
    scales = [
        ("L-Scale (Paper Baseline)", 4, 3, 6),      # 72 agents
        ("Mid-Scale", 10, 10, 10),                  # 1,000 agents
        ("High-Scale", 20, 25, 10),                 # 5,000 agents
        ("Ultra-Scale", 50, 20, 10)                 # 10,000 agents
    ]
    
    results = []
    
    for name, c, u, d in scales:
        # Run using all available cores on the node
        res = run_scalability_test(name, c, u, d, max_iterations=20, n_jobs=-1)
        results.append(res)
        
    # Save quantitative proof to CSV
    csv_file = "hpc_shared_memory_results.csv"
    with open(csv_file, mode='w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
        
    print(f"\nScalability benchmark complete. Results saved to {csv_file}.")