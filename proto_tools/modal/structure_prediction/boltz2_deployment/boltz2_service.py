"""Boltz2 Modal service.

Delegates to proto-tools ``run_boltz2`` for parameter validation,
environment setup, and model inference.  The build-time warmup creates the
micromamba env and downloads weights, both persisted on the Modal volume via
``PROTO_MODEL_CACHE``.
"""

from pathlib import Path
from typing import Any

import modal

from proto_tools.modal.app import HF_TOKEN_SECRET, MODEL_CACHE, SCALEDOWN_WINDOW, SERVICE_RETRIES, get_app_for_service
from proto_tools.modal.base_images import GPU_BASE, with_proto_tools
from proto_tools.modal.gpu_profiles import GPU_DEFAULT
from proto_tools.modal.manifest import SERVICE_MODAL_TIMEOUTS
from proto_tools.modal.registry import register_tools
from proto_tools.modal.utils import (
    RUNTIME_ENV,
    container_backends,
    ensure_gpu_ready,
    env_for,
    persist_backends,
    run_tool_call,
)

_BOLTZ2_CACHE_DIR = Path("/weights/boltz2")


def _warmup() -> None:
    """Warm the default config at deploy time.

    Clear the Boltz2 weights directory on failure so a partial Hugging Face
    download on the volume does not cause subsequent builds to fail.

    Warms every backend this container can run, so each backend's environment is baked
    into the image instead of being built inside a request.
    """
    import shutil

    from proto_tools.tools.structure_prediction.boltz2 import Boltz2Config
    from proto_tools.tools.structure_prediction.boltz2.boltz2 import (
        example_input,
        run_boltz2,
    )

    try:
        for backend in container_backends("Boltz2Service", "boltz2"):
            run_boltz2(example_input(), Boltz2Config(use_msa=False, verbose=3, backend=backend))
    except Exception:
        if _BOLTZ2_CACHE_DIR.exists():
            # Image build has no logging handlers; stdout is what reaches the build log.
            print(f"Clearing {_BOLTZ2_CACHE_DIR} after warmup failure")  # noqa: T201
            shutil.rmtree(_BOLTZ2_CACHE_DIR)
        raise


image = with_proto_tools(GPU_BASE, overrides="boltz2", overrides_dir=Path(__file__).parent)
image = (
    image.env(
        {
            **env_for(),
            # HF_HOME routes HuggingFace-backed weights (boltz downloads its own
            # checkpoints from HF) onto the persistent Modal volume. Restored
            # from the pre-refactor service; without it, weights land in the
            # container's ephemeral filesystem.
            "HF_HOME": "/weights",
        }
    )
    .run_function(
        _warmup, gpu=GPU_DEFAULT, volumes={"/weights": MODEL_CACHE}, secrets=[HF_TOKEN_SECRET], include_source=False
    )
    .env(RUNTIME_ENV)
)


app = get_app_for_service("Boltz2Service")


@app.cls(
    include_source=False,
    image=image,
    gpu=GPU_DEFAULT,
    scaledown_window=SCALEDOWN_WINDOW,
    volumes={"/weights": MODEL_CACHE},
    timeout=SERVICE_MODAL_TIMEOUTS["Boltz2Service"],
    retries=SERVICE_RETRIES,
    secrets=[HF_TOKEN_SECRET],
)
@register_tools({"boltz2-prediction": "predict", "boltz2-affinity": "affinity"})
class Boltz2Service:
    """Modal service for Boltz2 structure and binding-affinity prediction."""

    @modal.enter()
    def setup(self) -> None:
        """Start one persistent worker per backend, so the models stay loaded across requests."""
        ensure_gpu_ready("boltz2")
        self._persist_ctx = persist_backends("Boltz2Service", "boltz2")

    @modal.exit()
    def teardown(self) -> None:
        """Shut the persistent workers down on container shutdown."""
        self._persist_ctx.close()

    @modal.method()
    def predict(self, input_dict: dict[str, Any], config_dict: dict[str, Any]) -> dict[str, Any]:
        """Run Boltz2 structure prediction.

        Args:
            input_dict (dict[str, Any]): Mapping of input names to their serialized values.
            config_dict (dict[str, Any]): Mapping of configuration parameter names to values.

        Returns:
            dict[str, Any]: Structure prediction results with metrics.
        """
        from proto_tools.tools.structure_prediction.boltz2 import (
            Boltz2Config,
            Boltz2Input,
        )
        from proto_tools.tools.structure_prediction.boltz2.boltz2 import run_boltz2

        return run_tool_call(run_boltz2, Boltz2Input, Boltz2Config, input_dict, config_dict)

    @modal.method()
    def affinity(self, input_dict: dict[str, Any], config_dict: dict[str, Any]) -> dict[str, Any]:
        """Run Boltz2 binding-affinity prediction.

        Shares the persistent ``boltz2`` workers started in ``setup`` — ``run_boltz2_affinity``
        dispatches to the same toolkit, on whichever backend the config names.

        Args:
            input_dict (dict[str, Any]): Mapping of input names to their serialized values.
            config_dict (dict[str, Any]): Mapping of configuration parameter names to values.

        Returns:
            dict[str, Any]: Affinity prediction results with metrics.
        """
        from proto_tools.tools.structure_prediction.boltz2 import (
            Boltz2AffinityConfig,
            Boltz2AffinityInput,
        )
        from proto_tools.tools.structure_prediction.boltz2.boltz2_affinity import run_boltz2_affinity

        return run_tool_call(
            run_boltz2_affinity,
            Boltz2AffinityInput,
            Boltz2AffinityConfig,
            input_dict,
            config_dict,
        )
