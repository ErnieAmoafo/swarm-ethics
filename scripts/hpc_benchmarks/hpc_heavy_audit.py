"""
HPC Shared Memory Scalability - Phase 2 (Real-World Audit Simulation)
Simulates the computational cost of running actual ML-based ethical audits 
(e.g., Bias evaluation, LLM inference) for every agent.
"""

import sys
from pathlib import Path
import time
import os
import csv
import numpy as np

# Dynamically resolve the project root
project_root = Path(__file__).resolve().parent.parent.parent
src_path = project_root / "src"
if str(src_path) not in sys.path:
    sys.path.insert(0, str(src_path))

from swarmethics.hierarchy import generate_hierarchy
from swarmethics.algos.pso import pso_step
from swarmethics.metrics import metrics

def simulate_audit_cost(num_agents):
    """
    Simulates the CPU workload of evaluating an AI model for ethics compliance.
    Does heavy matrix multiplication to bottleneck the CPU, mimicking 
    real-world LLM/neural network inference costs per agent.
    """
    # Create dummy matrices to simulate neural network weights (e.g., 256x256)
    # We scale the workload by the number of agents
    A = np.random.rand(num_agents, 128)
    B = np.random.rand(128, 128)
    
    # Heavy computation: matrix multiplication and activation function (tanh)
    _ = np.tanh(np.dot(A, B))

def run_heavy_audit_benchmark(scale_name, C, U, D, max_iterations=5):
    """
    Runs the PSO benchmark with an injected computational audit cost.
    """
    total_agents = C * U * D
    print(f"\n--- Initializing Phase 2: {scale_name} ({total_agents:,} Agents) ---")
    
    h = generate_hierarchy(C=C, U=U, D=D, dims=5, seed=42)
    cfg = {'omega': 0.7, 'c1': 1.5, 'c2': 1.5, 'lr': 1.0}
    
    start_time = time.perf_counter()
    
    for i in range(max_iterations):
        # 1. The Mathematical Swarm Update (Extremely Fast, as proven in Phase 1)
        pso_step(h, cfg)
        
        # 2. The Real-World Audit Simulation (CPU Heavy)
        # In reality, this would evaluate the new positions using an ML model
        simulate_audit_cost(total_agents)
        
    end_time = time.perf_counter()
    total_time = end_time - start_time
    time_per_iter = total_time / max_iterations
    
    print(f"Results for {scale_name}:")
    print(f"  Total Agents: {total_agents:,}")
    print(f"  Avg Runtime:  {time_per_iter:.4f} sec/iter")
    
    return {
        'Scale': scale_name,
        'Agents': total_agents,
        'Sec_Per_Iter': round(time_per_iter, 4)
    }

if __name__ == "__main__":
    # We step down the scale because the heavy audit will crash a local PC quickly
    scales = [
        ("Base Scale", 4, 3, 6),                     # 72 agents
        ("Institutional Scale", 10, 10, 10),         # 1,000 agents
        ("City Scale", 20, 25, 10),                  # 5,000 agents
        ("National Scale", 50, 50, 50)               # 125,000 agents (Will likely take a long time!)
    ]
    
    results = []
    
    for name, c, u, d in scales:
        res = run_heavy_audit_benchmark(name, c, u, d, max_iterations=10)
        results.append(res)
        
    csv_file = "hpc_phase2_heavy_audit_results.csv"
    with open(csv_file, mode='w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
        
    print(f"\nPhase 2 benchmark complete. Results saved to {csv_file}.")