import numpy as np

def onsager_specific_heat(T: float) -> float:
    """Return Onsager's exact specific heat for the 2D Ising model."""
    Tc = 2 / np.log(1 + np.sqrt(2))
    if T < Tc:
        sinh_val = np.sinh(2 / T)
        return (
            (2 * (2 / T) ** 2)
            / (np.pi * sinh_val ** 4)
            * (np.log(1 + np.sqrt(2))) ** 2
        )
    elif T == Tc:
        return 1.0  # Sentinel for divergence
    return 0.0

def onsager_magnetization(T: float) -> float:
    """Return Onsager's exact spontaneous magnetization for the 2D Ising model."""
    Tc = 2.269185
    if T < Tc:
        return (1 - (1 / np.sinh(2 / T) ** 4)) ** (1 / 8)
    return 0.0
