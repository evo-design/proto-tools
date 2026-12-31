"""CPU usage warnings for ESM2 checkpoints."""

CPU_FRIENDLY_CHECKPOINTS = ("esm2_t6_8M_UR50D", "esm2_t12_35M_UR50D", "esm2_t30_150M_UR50D")


def esm2_cpu_warning(model_checkpoint: str) -> str | None:
    """Return a CPU slowdown warning for ``model_checkpoint``, or None for small checkpoints.

    Args:
        model_checkpoint (str): ESM2 checkpoint name.

    Returns:
        str | None: Warning suggesting smaller checkpoints or ``device='gpu'``, or None if
            the checkpoint is CPU-friendly.
    """
    if model_checkpoint in CPU_FRIENDLY_CHECKPOINTS:
        return None
    return (
        f"{model_checkpoint} is slow on cpu; use a smaller checkpoint ({', '.join(CPU_FRIENDLY_CHECKPOINTS)}) "
        "or device='gpu'"
    )
