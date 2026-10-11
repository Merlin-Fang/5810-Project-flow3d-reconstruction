"""Model registry for the released PCN training pipeline."""


def build_model(config):
    if config.model_name == "refinement_fm":
        from .refinement_fm import build_model as build
        return build(config)
    if config.model_name not in {"ca_enc_fm", "cross_attn"}:
        raise ValueError(f"unsupported model: {config.model_name!r}")
    from .ca_enc_fm import build_model as build
    return build(config)


def sample(model, config, conditioning, key, n_sample):
    if config.model_name == "refinement_fm":
        raise ValueError("refinement starts from Q; use sample_from_source or sample_cascade")
    from .ca_enc_fm import sample as generate
    return generate(model, config, conditioning, key, n_sample)
