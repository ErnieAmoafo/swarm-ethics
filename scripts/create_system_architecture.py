#!/usr/bin/env python3
"""Generate publication-quality system architecture diagram."""

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch


def create_improved_system_architecture(output_path):
    """Create comprehensive system architecture diagram."""

    fig = plt.figure(figsize=(14, 10))
    ax = fig.add_subplot(111)
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 10)
    ax.axis('off')

    # Professional color scheme
    macro_color = '#2E86AB'      # Deep blue for countries
    meso_color = '#06A77D'       # Teal for universities
    micro_color = '#D62246'      # Crimson for departments
    arrow_up = '#6C757D'         # Gray for aggregation
    arrow_down = '#FF6B35'       # Orange for influence

    # ===== TITLE =====
    ax.text(7, 9.5, 'Multi-Layer Ethical Governance Architecture',
            ha='center', va='center', fontsize=18, fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.5', facecolor='white', edgecolor='black', linewidth=2))

    # ===== MACRO LEVEL (COUNTRIES) =====
    ax.text(7, 8.7, 'Macro Level: Countries (Regulatory Authorities)',
            ha='center', va='center', fontsize=12, fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='#E8F4F8', edgecolor=macro_color, linewidth=1.5))

    # Country positions
    country_positions = [(2.5, 7.5), (7, 7.5), (11.5, 7.5)]
    country_labels = ['Country 1', 'Country 2', 'Country 3']
    country_weights = [
        'w=[0.30,0.25,0.20,0.15,0.10]',
        'w=[0.25,0.30,0.20,0.15,0.10]',
        'w=[0.20,0.25,0.30,0.15,0.10]'
    ]
    country_emphasis = [
        'Priority: Fairness',
        'Priority: Privacy',
        'Priority: Explainability'
    ]

    country_boxes = []
    for i, (x, y) in enumerate(country_positions):
        # Country box
        box = FancyBboxPatch((x-1.2, y-0.45), 2.4, 0.9,
                             boxstyle="round,pad=0.05",
                             facecolor=macro_color, edgecolor='black',
                             linewidth=2, alpha=0.85)
        ax.add_patch(box)
        country_boxes.append((x, y))

        # Country label and weights
        ax.text(x, y+0.25, country_labels[i], ha='center', va='center',
                fontsize=10, fontweight='bold', color='white')
        ax.text(x, y, country_weights[i], ha='center', va='center',
                fontsize=7.5, color='white', family='monospace')
        ax.text(x, y-0.25, country_emphasis[i], ha='center', va='center',
                fontsize=7, color='white', style='italic')

    # ===== MESO LEVEL (UNIVERSITIES) =====
    ax.text(7, 6.0, 'Meso Level: Universities (Institutional Policies)',
            ha='center', va='center', fontsize=12, fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='#E8F8F5', edgecolor=meso_color, linewidth=1.5))

    # Universities: 2 under Country 1, 3 under Country 2, 2 under Country 3
    univ_positions = [
        (1.8, 5.0), (3.2, 5.0),           # Country 1
        (5.8, 5.0), (7.0, 5.0), (8.2, 5.0),  # Country 2
        (10.8, 5.0), (12.2, 5.0)          # Country 3
    ]
    univ_labels = ['U₁', 'U₂', 'U₃', 'U₄', 'U₅', 'U₆', 'U₇']
    univ_countries = [0, 0, 1, 1, 1, 2, 2]  # which country each univ belongs to

    univ_boxes = []
    for i, (x, y) in enumerate(univ_positions):
        # University box
        box = FancyBboxPatch((x-0.5, y-0.3), 1.0, 0.6,
                             boxstyle="round,pad=0.03",
                             facecolor=meso_color, edgecolor='black',
                             linewidth=1.5, alpha=0.85)
        ax.add_patch(box)
        univ_boxes.append((x, y))

        # Label
        ax.text(x, y, univ_labels[i], ha='center', va='center',
                fontsize=9, fontweight='bold', color='white')

        # Connection to country (aggregation arrow up)
        country_idx = univ_countries[i]
        cx, cy = country_boxes[country_idx]
        arrow = FancyArrowPatch((x, y+0.3), (cx, cy-0.45),
                               arrowstyle='->', mutation_scale=15,
                               color=arrow_up, linewidth=2, alpha=0.6,
                               linestyle='--')
        ax.add_patch(arrow)

    # ===== MICRO LEVEL (DEPARTMENTS) =====
    ax.text(7, 3.5, 'Micro Level: Departments (Operational Units)',
            ha='center', va='center', fontsize=12, fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='#FFF0F5', edgecolor=micro_color, linewidth=1.5))

    # Departments: show 2-3 per university for clarity
    dept_positions = [
        # U1: 2 depts
        (1.5, 2.5), (2.1, 2.5),
        # U2: 2 depts
        (2.9, 2.5), (3.5, 2.5),
        # U3: 3 depts
        (5.3, 2.5), (5.9, 2.5), (6.5, 2.5),
        # U4: 2 depts
        (6.8, 2.5), (7.4, 2.5),
        # U5: 3 depts
        (7.7, 2.5), (8.3, 2.5), (8.9, 2.5),
        # U6: 2 depts
        (10.5, 2.5), (11.1, 2.5),
        # U7: 2 depts
        (11.9, 2.5), (12.5, 2.5)
    ]
    dept_univs = [0, 0, 1, 1, 2, 2, 2, 3, 3, 4, 4, 4, 5, 5, 6, 6]

    dept_boxes = []
    for i, (x, y) in enumerate(dept_positions):
        # Department circle
        circle = Circle((x, y), 0.22, facecolor=micro_color,
                       edgecolor='black', linewidth=1.2, alpha=0.85)
        ax.add_patch(circle)
        dept_boxes.append((x, y))

        # Label
        ax.text(x, y, f'D{i+1}', ha='center', va='center',
                fontsize=7, fontweight='bold', color='white')

        # Connection to university (aggregation arrow up)
        univ_idx = dept_univs[i]
        ux, uy = univ_boxes[univ_idx]
        arrow = FancyArrowPatch((x, y+0.22), (ux, uy-0.3),
                               arrowstyle='->', mutation_scale=12,
                               color=arrow_up, linewidth=1.5, alpha=0.5,
                               linestyle='--')
        ax.add_patch(arrow)

    # ===== EXAMPLE COMPLIANCE VECTORS =====
    ax.text(7, 1.7, 'Compliance Vectors x ∈ [0,1]⁵',
            ha='center', va='center', fontsize=10, fontweight='bold')

    # Show example compliance for a few departments
    example_dept_idx = [0, 6, 12]
    example_vectors = [
        'x=[0.85,0.78,0.82,0.91,0.88]',
        'x=[0.92,0.89,0.87,0.93,0.90]',
        'x=[0.88,0.91,0.85,0.89,0.87]'
    ]

    for idx, vec_str in zip(example_dept_idx, example_vectors):
        dx, dy = dept_boxes[idx]
        ax.text(dx, dy-0.45, vec_str, ha='center', va='top',
                fontsize=6, family='monospace',
                bbox=dict(boxstyle='round,pad=0.2', facecolor='white',
                         edgecolor=micro_color, linewidth=0.8, alpha=0.9))

    # ===== DIMENSIONS LEGEND =====
    dim_text = '5 Compliance Dimensions:\n' \
               '1. Fairness  2. Privacy  3. Explainability\n' \
               '4. Security  5. Accountability'
    ax.text(0.5, 1.0, dim_text, ha='left', va='center',
            fontsize=8, family='monospace',
            bbox=dict(boxstyle='round,pad=0.4', facecolor='#FFFACD',
                     edgecolor='black', linewidth=1))

    # ===== OPTIMIZATION INFO =====
    opt_text = 'Optimization:\n' \
               'f(x) = w·x - λ‖Δx‖₁\n' \
               'Methods: PSO, NSGA-II, GA\n' \
               'Fixed iterations per scale'
    ax.text(13.5, 1.0, opt_text, ha='right', va='center',
            fontsize=8, family='monospace',
            bbox=dict(boxstyle='round,pad=0.4', facecolor='#E0FFE0',
                     edgecolor='black', linewidth=1))

    # ===== INFORMATION FLOW LEGEND =====
    # Aggregation arrow
    agg_arrow = FancyArrowPatch((0.5, 0.2), (1.5, 0.2),
                               arrowstyle='->', mutation_scale=20,
                               color=arrow_up, linewidth=3, linestyle='--')
    ax.add_patch(agg_arrow)
    ax.text(2.0, 0.2, 'Aggregation (Bottom-Up)', ha='left', va='center',
            fontsize=9, fontweight='bold', color=arrow_up)

    # Influence arrow
    inf_arrow = FancyArrowPatch((7.0, 0.2), (8.0, 0.2),
                               arrowstyle='->', mutation_scale=20,
                               color=arrow_down, linewidth=3)
    ax.add_patch(inf_arrow)
    ax.text(8.5, 0.2, 'Influence (Top-Down)', ha='left', va='center',
            fontsize=9, fontweight='bold', color=arrow_down)

    # Add influence arrows from countries to universities
    for i in [0, 1, 2]:
        cx, cy = country_boxes[i]
        # Find first university under this country
        for j, univ_c in enumerate(univ_countries):
            if univ_c == i:
                ux, uy = univ_boxes[j]
                arrow = FancyArrowPatch((cx-0.3, cy-0.5), (ux+0.2, uy+0.32),
                                       arrowstyle='->', mutation_scale=15,
                                       color=arrow_down, linewidth=2.5, alpha=0.4)
                ax.add_patch(arrow)
                break

    # Add influence arrows from universities to departments
    for i, (dx, dy) in enumerate(dept_boxes):
        univ_idx = dept_univs[i]
        ux, uy = univ_boxes[univ_idx]
        # Add downward influence arrow from university to department
        arrow = FancyArrowPatch((ux-0.2, uy-0.32), (dx, dy+0.24),
                               arrowstyle='->', mutation_scale=12,
                               color=arrow_down, linewidth=1.5, alpha=0.4)
        ax.add_patch(arrow)

    # Save figure
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()

    print(f"✅ Created improved system architecture: {output_path}")


if __name__ == '__main__':
    import os
    output_path = os.path.join(os.path.dirname(__file__),
                               '../docs/figures/system_architecture.png')
    create_improved_system_architecture(output_path)
