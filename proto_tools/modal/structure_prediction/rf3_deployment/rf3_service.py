"""RF3 (RoseTTAFold3) Modal service.

Delegates to proto-tools ``run_rf3_prediction`` for parameter validation,
environment setup, and model inference.  The build-time warmup creates the
tool's micromamba environment and downloads the RF3 checkpoint, both persisted
on the Modal volume via ``PROTO_MODEL_CACHE``.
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
    """Deploy-time: build the rf3 env + download weights, then warm the default config.

    Warms every backend this container can run, so each backend's environment is baked
    into the image instead of being built inside a request.
    """
    from proto_tools.tools.structure_prediction.rf3 import RF3Config
    from proto_tools.tools.structure_prediction.rf3.rf3_prediction import (
        example_input,
        run_rf3_prediction,
    )

    for backend in container_backends("RF3Service", "rf3"):
        run_rf3_prediction(example_input(), RF3Config(use_msa=False, backend=backend))


image = (
    with_proto_tools(GPU_BASE)
    .env(env_for())
    .run_function(
        _warmup, gpu=GPU_DEFAULT, volumes={"/weights": MODEL_CACHE}, secrets=[HF_TOKEN_SECRET], include_source=False
    )
    .env(RUNTIME_ENV)
)


app = get_app_for_service("RF3Service")


@app.cls(
    include_source=False,
    image=image,
    gpu=GPU_DEFAULT,
    scaledown_window=SCALEDOWN_WINDOW,
    volumes={"/weights": MODEL_CACHE},
    timeout=SERVICE_MODAL_TIMEOUTS["RF3Service"],
    retries=SERVICE_RETRIES,
    secrets=[HF_TOKEN_SECRET],
)
@register_tools({"rf3-prediction": "predict"})
class RF3Service:
    """Modal service for RoseTTAFold3 structure prediction."""

    @modal.enter()
    def setup(self) -> None:
        """Start one persistent worker per backend, so the models stay loaded across requests."""
        ensure_gpu_ready("rf3")
        self._persist_ctx = persist_backends("RF3Service", "rf3")

    @modal.exit()
    def teardown(self) -> None:
        """Shut the persistent workers down on container shutdown."""
        self._persist_ctx.close()

    @modal.method()
    def predict(self, input_dict: dict[str, Any], config_dict: dict[str, Any]) -> dict[str, Any]:
        """Run RoseTTAFold3 structure prediction.

        Args:
            input_dict (dict[str, Any]): Mapping of input names to their serialized values.
            config_dict (dict[str, Any]): Mapping of configuration parameter names to values.

        Returns:
            dict[str, Any]: Structure prediction results with metrics.
        """
        from proto_tools.tools.structure_prediction.rf3 import (
            RF3Config,
            RF3Input,
        )
        from proto_tools.tools.structure_prediction.rf3.rf3_prediction import run_rf3_prediction

        return run_tool_call(run_rf3_prediction, RF3Input, RF3Config, input_dict, config_dict)
