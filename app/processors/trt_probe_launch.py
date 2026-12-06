"""Subprocess entry for the existing TensorRT probe worker.

``multiprocessing.Process`` does not expose a stdout pipe on Windows, so the
engine build is started with ``subprocess.Popen`` and this module as the
target. Retries, the 900 s timeout, FP16 whitelist and dynamic profiles stay
in ``ModelsProcessor``; this file only runs ``_probe_onnx_model_worker``.
"""


def main() -> None:
    import json
    import sys

    from app.processors.models_processor import _probe_onnx_model_worker

    with open(sys.argv[1], encoding="utf-8") as handle:
        config = json.load(handle)
    providers = []
    for provider in config["providers"]:
        if isinstance(provider, (list, tuple)):
            providers.append(provider[0])
        else:
            providers.append(provider)
    _probe_onnx_model_worker(
        config["model_path"],
        providers,
        config["trt_options"],
        config["session_options"],
    )


if __name__ == "__main__":
    main()
