"""
HPC Shared Memory Scalability Benchmark - Phase 1 (Global Scale)
Evaluates the execution time, memory footprint, and convergence speed of 
Regulatory-Graph PSO across massive multi-agent hierarchies up to 5 Million agents.
"""

import sys
from pathlib import Path
import time
import psutil
import os
import csv
import numpy as np
from joblib import Parallel, delayed

# Dynamically resolve the project root to fix ImportErrors
project_root = Path(__file__).resolve().parent.parent.parent
src_path = project_root / "src"
if str(src_path) not in sys.path:
    sys.path.insert(0, str(src_path))

from swarmethics.hierarchy import generate_hierarchy
from swarmethics.algos.pso import pso_step
from swarmethics.metrics import metrics

def get_memory_usage_mb():
    """Returns the current memory usage of the process in MB."""
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / (1024 * 1024)

def run_scalability_test(scale_name, C, U, D, max_iterations=20, n_jobs=-1):
    """
    Runs the PSO benchmark for a specific hierarchy scale.
    """
    total_agents = C * U * D
    print(f"\n--- Initializing Scale: {scale_name} ({total_agents:,} Departments) ---")
    
    # 1. Measure Memory during Initialization
    mem_before = get_memory_usage_mb()
    try:
        h = generate_hierarchy(C=C, U=U, D=D, dims=5, seed=42)
    except MemoryError:
        print(f"  [!] OUT OF MEMORY ERROR during initialization of {total_agents:,} agents.")
        return {
            'Scale': scale_name, 'Agents': total_agents, 'Cores': n_jobs if n_jobs > 0 else os.cpu_count(),
            'Memory_MB': 'OOM', 'Sec_Per_Iter': 'OOM', 'Convergence_Iter': 'Failed'
        }
        
    mem_after = get_memory_usage_mb()
    peak_memory = mem_after - mem_before
    
    cfg = {'omega': 0.7, 'c1': 1.5, 'c2': 1.5, 'lr': 1.0}
    
    # 2. Measure Runtime & Convergence
    start_time = time.perf_counter()
    convergence_iter = -1
    
    for i in range(max_iterations):
        try:
            pso_step(h, cfg)
        except MemoryError:
            print(f"  [!] OUT OF MEMORY ERROR during PSO Step {i}.")
            return {
                'Scale': scale_name, 'Agents': total_agents, 'Cores': n_jobs if n_jobs > 0 else os.cpu_count(),
                'Memory_MB': round(peak_memory, 2), 'Sec_Per_Iter': 'OOM', 'Convergence_Iter': 'Failed'
            }
            
        m = metrics(h)
        if m['mean_fitness'] >= 0.95 and convergence_iter == -1:
            convergence_iter = i + 1
            
    end_time = time.perf_counter()
    total_time = end_time - start_time
    time_per_iter = total_time / max_iterations
    
    print(f"Results for {scale_name}:")
    print(f"  Total Agents: {total_agents:,}")
    print(f"  Peak Memory:  {peak_memory:.2f} MB")
    print(f"  Avg Runtime:  {time_per_iter:.4f} sec/iter")
    
    return {
        'Scale': scale_name,
        'Agents': total_agents,
        'Cores': n_jobs if n_jobs > 0 else os.cpu_count(),
        'Memory_MB': round(peak_memory, 2),
        'Sec_Per_Iter': round(time_per_iter, 4),
        'Convergence_Iter': convergence_iter
    }

if __name__ == "__main__":
    # Pushing the limits to find the memory wall
    scales = [
        ("Ultra-Scale (Baseline)", 50, 20, 10),      # 10,000 agents
        ("National Scale", 50, 50, 50),              # 125,000 agents
        ("Continental Scale", 100, 100, 100),        # 1,000,000 agents
        ("Global Scale", 200, 200, 125)              # 5,000,000 agents
    ]
    
    results = []
    
    for name, c, u, d in scales:
        res = run_scalability_test(name, c, u, d, max_iterations=20, n_jobs=-1)
        results.append(res)
        
        # Safety break if we hit the wall to prevent crashing the whole node
        if res['Memory_MB'] == 'OOM' or res['Sec_Per_Iter'] == 'OOM':
            print("Hardware limit reached. Stopping further scale tests.")
            break
            
    csv_file = "hpc_phase1_global_scale_results.csv"
    with open(csv_file, mode='w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
        
    print(f"\nPhase 1 benchmark complete. Results saved to {csv_file}.")