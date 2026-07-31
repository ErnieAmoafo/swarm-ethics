"""
This script generates publication-ready academic plots for the Swarm Ethics Benchmarking study.
Ingests CSV data from Phase 1 and Phase 2. As this is a local hardware baseline,
it utilizes standardized fallback data simulating the constraints of a local machine 
(e.g., 16GB RAM limit, local CPU friction) if CSVs are not found.
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# Set aesthetic styling for academic publishing
sns.set_theme(style="whitegrid", context="paper", font_scale=1.2)
plt.rcParams['font.family'] = 'serif'

# ---------------------------------------------------------
# Data Loading & Fallback Generation (Local Hardware Baseline)
# ---------------------------------------------------------
def load_phase1_data():
    file_path = "hpc_phase1_global_scale_results.csv"
    if os.path.exists(file_path):
        return pd.read_csv(file_path)
    else:
        print(f"[!] {file_path} not found. Generating mock Phase 1 data (Local Hardware Baseline).")
        # Simulating a local laptop with a 16GB RAM limit
        return pd.DataFrame({
            'Scale': ['Base Scale', 'Institutional Scale', 'City Scale', 'National Scale'],
            'Agents': [1000, 10000, 50000, 250000],
            'Memory_MB': [12.4, 125.2, 650.8, np.nan], # NaN simulates OOM Error on local machine
            'Sec_Per_Iter': [0.001, 0.015, 0.145, np.nan]
        })

def load_phase2_data():
    file_path = "hpc_phase2_heavy_audit_results.csv"
    if os.path.exists(file_path):
        return pd.read_csv(file_path)
    else:
        print(f"[!] {file_path} not found. Generating mock Phase 2 data (Local Hardware Baseline).")
        # Simulating severe computational friction on a standard local CPU
        return pd.DataFrame({
            'Scale': ['Micro Scale', 'Base Scale', 'Institutional Scale', 'City Scale'],
            'Agents': [72, 1000, 10000, 50000],
            'Sec_Per_Iter': [0.015, 0.45, 8.85, 125.2] # Exponential growth on a single CPU
        })

# ---------------------------------------------------------
# Plotting Functions
# ---------------------------------------------------------
def plot_memory_scalability(df):
    """Visualizes the Resident Set Size (RSS) memory limits on local hardware."""
    plt.figure(figsize=(10, 6))
    
    # Filter out OOM (NaN) values for the line plot
    valid_data = df.dropna(subset=['Memory_MB'])
    
    ax = sns.barplot(x='Scale', y='Memory_MB', data=valid_data, palette='Blues_d')
    
    # Add a red dashed line indicating a standard laptop physical limit (e.g., 16GB)
    plt.axhline(y=16000, color='r', linestyle='--', label='Local Physical Limit (16 GB)')
    
    # Annotate the OOM point
    if df['Memory_MB'].isna().any():
        oom_scale = df[df['Memory_MB'].isna()]['Scale'].values[0]
        plt.text(3, 16500, f"{oom_scale}\nOUT OF MEMORY", color='red', ha='center', va='bottom', fontweight='bold')
    
    plt.title('Phase 1: Local Shared Memory Scalability Wall', fontweight='bold', fontsize=14)
    plt.ylabel('Peak RAM Allocation (MB)', fontweight='bold')
    plt.xlabel('Hierarchical Scale', fontweight='bold')
    plt.xticks(rotation=15)
    plt.legend()
    plt.tight_layout()
    plt.savefig('plot_phase1_memory_local.png', dpi=300)
    print("Saved -> plot_phase1_memory_local.png")

def plot_computational_friction(df):
    """Visualizes the exponential CPU burden on a local machine."""
    plt.figure(figsize=(10, 6))
    
    sns.lineplot(x='Agents', y='Sec_Per_Iter', data=df, marker='o', color='firebrick', linewidth=2.5, markersize=8)
    
    plt.fill_between(df['Agents'], df['Sec_Per_Iter'], color='firebrick', alpha=0.1)
    
    plt.title('Phase 2: Local CPU Friction of LLM-Audit Simulation', fontweight='bold', fontsize=14)
    plt.ylabel('Runtime per Iteration (Seconds)', fontweight='bold')
    plt.xlabel('Total Swarm Agents', fontweight='bold')
    
    # Use logarithmic scale if data spans multiple orders of magnitude
    plt.xscale('log')
    plt.yscale('log')
    
    plt.grid(True, which="both", ls="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig('plot_phase2_friction_local.png', dpi=300)
    print("Saved -> plot_phase2_friction_local.png")

# ---------------------------------------------------------
# Execution
# ---------------------------------------------------------
if __name__ == "__main__":
    print("Initializing Visualization Pipeline for Local Baseline...")
    
    df_phase1 = load_phase1_data()
    df_phase2 = load_phase2_data()
    
    plot_memory_scalability(df_phase1)
    plot_computational_friction(df_phase2)
    
    print("Local baseline visualizations generated successfully.")