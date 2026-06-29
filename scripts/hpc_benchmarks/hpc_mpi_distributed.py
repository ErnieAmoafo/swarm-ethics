"""
HPC Distributed Memory Scalability Benchmark (MPI)
Distributes the multi-agent compliance evaluation across a cluster network.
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
from swarmethics.metrics import metrics
from mpi4py import MPI
import numpy as np
import time


def distributed_pso_eval(h, comm, rank, size):
    """
    Distributes the fitness evaluation of the swarm across MPI nodes.
    """
    total_agents = h.C * h.U * h.D
    
    # Calculate chunk sizes for each MPI rank
    chunk_size = total_agents // size
    remainder = total_agents % size
    
    start_idx = rank * chunk_size + min(rank, remainder)
    end_idx = start_idx + chunk_size + (1 if rank < remainder else 0)
    
    # Extract local slice of the agent vector
    # Reshape hierarchy to a flat array for easy slicing
    flat_depts = h.dept_vecs.reshape(total_agents, -1)
    local_depts = flat_depts[start_idx:end_idx]
    
    # Perform heavy fitness calculation locally
    # (Placeholder for the actual fitness function from swarmethics.algos)
    local_fitness = np.sum(local_depts, axis=1) * 0.9  
    
    # Gather all fitness scores back to the master node (Rank 0)
    global_fitness = None
    if rank == 0:
        global_fitness = np.empty(total_agents, dtype=np.float64)
        
    counts = tuple(chunk_size + (1 if r < remainder else 0) for r in range(size))
    displacements = tuple(sum(counts[:r]) for r in range(size))
    
    comm.Gatherv(sendbuf=local_fitness, 
                 recvbuf=(global_fitness, counts, displacements, MPI.DOUBLE), 
                 root=0)
                 
    return global_fitness

if __name__ == "__main__":
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()
    
    # Initialize 10,000 agents only on Master to save memory, 
    # then broadcast structural configs to workers
    h = None
    if rank == 0:
        print(f"Initializing MPI Cluster with {size} nodes...")
        h = generate_hierarchy(C=50, U=20, D=10, dims=5, seed=42) # 10,000 Agents
        start_time = time.perf_counter()
        
    # Broadcast the hierarchy object to all worker nodes
    h = comm.bcast(h, root=0)
    
    # Run Distributed Evaluation
    for iteration in range(10):
        global_fit = distributed_pso_eval(h, comm, rank, size)
        
    if rank == 0:
        end_time = time.perf_counter()
        print(f"Distributed execution completed.")
        print(f"Total time for 10 iterations: {end_time - start_time:.4f} seconds")