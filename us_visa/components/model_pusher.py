"""Promotion is deliberately disabled until the new artifact has a reviewed deployment contract."""


class ModelPusher:
    def __init__(self, model_evaluation_artifact, model_pusher_config):
        self.evaluation = model_evaluation_artifact
        self.config = model_pusher_config

    def initiate_model_pusher(self):
        raise RuntimeError(
            "Automatic model promotion is disabled. The historical candidate must not "
            "replace the legacy S3 production artifact."
        )
