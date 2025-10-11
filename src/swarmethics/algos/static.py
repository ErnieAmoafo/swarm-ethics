from ..hierarchy import Hierarchy


def static_step(h: Hierarchy):
    """No-op baseline retaining the initial departmental compliance vectors."""
    h.dept_vels.fill(0.0)
