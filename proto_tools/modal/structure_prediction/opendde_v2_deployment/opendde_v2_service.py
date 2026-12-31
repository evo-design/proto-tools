"""OpenDDE-v2 Modal service.

Delegates to proto-tools ``run_opendde_v2_prediction`` for parameter validation, environment setup, and structure
prediction. The build-time warmup creates the tool env and downloads the default checkpoint, both
persisted on the Modal volume via ``PROTO_MODEL_CACHE``.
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
    """Deploy-time: build the env (both bundled checkpoints) and fold once with the default one.

    ``use_msa=False`` so the build stages weights rather than also searching the ColabFold server,
    which is slow, external, and unrelated to whether the image is sound. Matches chai1 and protenix.

    Warms every backend this container can run, so each backend's environment is baked
    into the image instead of being built inside a request.
    """
    from proto_tools.tools.structure_prediction.opendde_v2.opendde_v2_prediction import (
        OpenDDEV2Config,
        example_input,
        run_opendde_v2_prediction,
    )

    for backend in container_backends("OpenDDEV2Service", "opendde_v2"):
        run_opendde_v2_prediction(example_input(), OpenDDEV2Config(use_msa=False, backend=backend))


image = (
    with_proto_tools(GPU_BASE)
    .env(env_for())
    .run_function(
        _warmup, gpu=GPU_DEFAULT, volumes={"/weights": MODEL_CACHE}, secrets=[HF_TOKEN_SECRET], include_source=False
    )
    .env(RUNTIME_ENV)
)


app = get_app_for_service("OpenDDEV2Service")


@app.cls(
    include_source=False,
    image=image,
    gpu=GPU_DEFAULT,
    scaledown_window=SCALEDOWN_WINDOW,
    volumes={"/weights": MODEL_CACHE},
    timeout=SERVICE_MODAL_TIMEOUTS["OpenDDEV2Service"],
    retries=SERVICE_RETRIES,
    secrets=[HF_TOKEN_SECRET],
)
@register_tools({"opendde-v2-prediction": "predict"})
class OpenDDEV2Service:
    """Modal service for OpenDDE-v2 structure prediction."""

    @modal.enter()
    def setup(self) -> None:
        """Start one persistent worker per backend, so the models stay loaded across requests."""
        ensure_gpu_ready("opendde_v2")
        self._persist_ctx = persist_backends("OpenDDEV2Service", "opendde_v2")

    @modal.exit()
    def teardown(self) -> None:
        """Shut the persistent workers down on container shutdown."""
        self._persist_ctx.close()

    @modal.method()
    def predict(self, input_dict: dict[str, Any], config_dict: dict[str, Any]) -> dict[str, Any]:
        """Predict a structure from sequence input.

        Args:
            input_dict (dict[str, Any]): Mapping of input names to their serialized values.
            config_dict (dict[str, Any]): Mapping of configuration parameter names to values.

        Returns:
            dict[str, Any]: Predicted structures and confidence metrics.
        """
        from proto_tools.tools.structure_prediction.opendde_v2.opendde_v2_prediction import (
            OpenDDEV2Config,
            OpenDDEV2Input,
            run_opendde_v2_prediction,
        )

        return run_tool_call(run_opendde_v2_prediction, OpenDDEV2Input, OpenDDEV2Config, input_dict, config_dict)
