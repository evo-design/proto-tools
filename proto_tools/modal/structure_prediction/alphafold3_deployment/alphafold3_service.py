"""AlphaFold3 Modal service.

Delegates to proto-tools ``run_alphafold3`` for parameter validation,
environment setup, and model inference. The build-time warmup builds the
tool environment and downloads the model parameters onto the Modal volume via
``PROTO_MODEL_CACHE``. The parameters are fetched from DeepMind's public URL
into the deploying workspace's own volume; they are never baked into the image.
"""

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


def _warmup() -> None:
    """Deploy-time: build the env and fetch the parameters, without searching for an MSA.

    Warms every backend this container can run, so each backend's environment is baked
    into the image instead of being built inside a request.
    """
    from proto_tools.tools.structure_prediction.alphafold3 import AlphaFold3Config
    from proto_tools.tools.structure_prediction.alphafold3.alphafold3 import (
        example_input,
        run_alphafold3,
    )

    for backend in container_backends("AlphaFold3Service", "alphafold3"):
        run_alphafold3(example_input(), AlphaFold3Config(use_msa=False, backend=backend))


image = (
    with_proto_tools(GPU_BASE)
    .env(env_for())
    .run_function(
        _warmup, gpu=GPU_DEFAULT, volumes={"/weights": MODEL_CACHE}, secrets=[HF_TOKEN_SECRET], include_source=False
    )
    .env(RUNTIME_ENV)
)


app = get_app_for_service("AlphaFold3Service")


@app.cls(
    include_source=False,
    image=image,
    gpu=GPU_DEFAULT,
    scaledown_window=SCALEDOWN_WINDOW,
    volumes={"/weights": MODEL_CACHE},
    timeout=SERVICE_MODAL_TIMEOUTS["AlphaFold3Service"],
    retries=SERVICE_RETRIES,
    secrets=[HF_TOKEN_SECRET],
)
@register_tools({"alphafold3-prediction": "predict"})
class AlphaFold3Service:
    """Modal service for AlphaFold3 structure prediction."""

    @modal.enter()
    def setup(self) -> None:
        """Start one persistent worker per backend, so the models stay loaded across requests."""
        ensure_gpu_ready("alphafold3")
        self._persist_ctx = persist_backends("AlphaFold3Service", "alphafold3")

    @modal.exit()
    def teardown(self) -> None:
        """Shut the persistent workers down on container shutdown."""
        self._persist_ctx.close()

    @modal.method()
    def predict(self, input_dict: dict[str, Any], config_dict: dict[str, Any]) -> dict[str, Any]:
        """Run AlphaFold3 structure prediction.

        Args:
            input_dict (dict[str, Any]): Mapping of input names to their serialized values.
            config_dict (dict[str, Any]): Mapping of configuration parameter names to values.

        Returns:
            dict[str, Any]: Structure prediction results with metrics.
        """
        from proto_tools.tools.structure_prediction.alphafold3 import (
            AlphaFold3Config,
            AlphaFold3Input,
        )
        from proto_tools.tools.structure_prediction.alphafold3.alphafold3 import run_alphafold3

        return run_tool_call(run_alphafold3, AlphaFold3Input, AlphaFold3Config, input_dict, config_dict)
