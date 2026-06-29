#!/bin/bash
#SBATCH --job-name=swarm_ethics_scaling
#SBATCH --output=logs/swarm_scaling_%j.out
#SBATCH --error=logs/swarm_scaling_%j.err
#SBATCH --nodes=4                   # Request 4 distinct compute nodes
#SBATCH --ntasks-per-node=16        # 16 MPI tasks/cores per node (64 total)
#SBATCH --mem=64G                   # Request 64 GB of RAM per node
#SBATCH --time=02:00:00             # Max wall-clock time 2 hours
#SBATCH --partition=standard        # Change to your specific cluster partition

# Load necessary HPC modules (adjust depending on the cluster environment)
module purge
module load python/3.12
module load openmpi/4.1

# Activate your virtual environment
source venv/bin/activate
export PYTHONPATH=src

echo "=========================================================="
echo "Starting Shared Memory Benchmark (Single Node, Multi-Core)"
echo "=========================================================="
python scripts/hpc_benchmarks/hpc_shared_memory.py

echo "=========================================================="
echo "Starting Distributed Memory Benchmark (MPI, 64 Cores)"
echo "=========================================================="
mpirun -np 64 python scripts/hpc_benchmarks/hpc_mpi_distributed.py

echo "Benchmarking complete."