"""Team prediction boundary. Importing this package does not import JAX."""

def load_cvae_predictor(*, checkpoint_path, allow_cpu=False):
    """Load the frozen prior-only CVAE bundle; checkpoint_path is a bundle directory."""
    from .cvae import load_cvae_predictor as load
    return load(checkpoint_path=checkpoint_path, allow_cpu=allow_cpu)

__all__ = ["load_cvae_predictor"]
