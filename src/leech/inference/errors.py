"""Exceptions shared across inference submodules."""


class InferenceConfigError(RuntimeError):
    """Raised when inference input shapes don't match the model's config."""
