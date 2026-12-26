from transformers import PretrainedConfig


class KaveriConfig(PretrainedConfig):
    model_type = "kaveri"

    def __init__(self, vocab_size=65536, hidden_size=384, num_hidden_layers=12, num_attention_heads=12,
                 intermediate_size=1536, max_position_embeddings=512, layer_norm_eps=1e-12, addon_rank=64,
                 pad_token_id=1, **kwargs):
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.intermediate_size = intermediate_size
        self.max_position_embeddings = max_position_embeddings
        self.layer_norm_eps = layer_norm_eps
        self.addon_rank = addon_rank
        super().__init__(pad_token_id=pad_token_id, **kwargs)
