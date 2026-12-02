# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from irwkv.config import IrwkvConfig, ModelConfig, replace
from irwkv.model_executor.model_loader import get_model
from irwkv.model_executor.models.rwkv7s import Rwkv7sForCausalLM
from irwkv.model_executor.models.rwkv7s_eagle3 import Eagle3Rwkv7sForCausalLM


def load_eagle_model(
    config: IrwkvConfig, target: Rwkv7sForCausalLM
) -> Eagle3Rwkv7sForCausalLM:
    spec = config.speculative_config
    assert spec is not None
    target_config = config.model_config
    draft_config = ModelConfig(
        model=spec.model,
        tokenizer=target_config.tokenizer,
        skip_tokenizer_init=True,
        dtype=target_config.dtype,
        trust_remote_code=target_config.trust_remote_code,
        max_model_len=target_config.max_model_len,
        hf_token=target_config.hf_token,
        enforce_eager=target_config.enforce_eager,
    )
    if draft_config.architecture != "Eagle3Rwkv7sForCausalLM":
        raise ValueError("RWKV-7S EAGLE-3 requires an Eagle3Rwkv7sForCausalLM draft")
    draft = get_model(
        irwkv_config=replace(
            config, model_config=draft_config, speculative_config=None
        ),
        model_config=draft_config,
        prefix="draft_model",
    )
    assert isinstance(draft, Eagle3Rwkv7sForCausalLM)
    if (
        draft.config.vocab_size != target.config.vocab_size
        or draft.config.target_hidden_size != target.config.hidden_size
        or draft.config.target_num_hidden_layers != target.config.num_hidden_layers
        or (
            not draft.has_own_embed_tokens
            and draft.config.hidden_size != target.config.hidden_size
        )
    ):
        raise ValueError("RWKV-7S draft and target model dimensions disagree")
    draft.maybe_share_target_embed(target)
    target.set_aux_hidden_state_layers(
        draft.get_eagle3_default_aux_hidden_state_layers()
    )
    return draft
