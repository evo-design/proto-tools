"""CPU run advice for ESM2 checkpoints."""

CPU_FRIENDLY_CHECKPOINTS = ("esm2_t6_8M_UR50D", "esm2_t12_35M_UR50D", "esm2_t30_150M_UR50D")


def esm2_cpu_warning(model_checkpoint: str) -> str | None:
    """Return the warning for running ``model_checkpoint`` on cpu, or None for a checkpoint small enough for cpu.

    Args:
        model_checkpoint (str): The ESM2 weights variant.

    Returns:
        str | None: Advice naming the smaller checkpoints and ``device='gpu'``, or None.
    """
    if model_checkpoint in CPU_FRIENDLY_CHECKPOINTS:
        return None
    return (
        f"{model_checkpoint} is slow on cpu; use a smaller checkpoint ({', '.join(CPU_FRIENDLY_CHECKPOINTS)}) "
        "or device='gpu'"
    )
