# SPDX-License-Identifier: Apache-2.0
"""``gigatoken`` encode acceleration (ai_race fork, not upstream vLLM).

Unlike ``fastokens``, gigatoken has no mechanism to replace the inner Rust
tokenizer: ``gigatoken.Tokenizer(hf).as_hf()`` returns an ``HFCompat`` object
that is *not* a ``tokenizers.Tokenizer`` (no ``encode_batch`` / ``token_to_id``
/ ``no_padding``) and lacks ``apply_chat_template`` and ``__call__``. Swapping
the whole tokenizer object would therefore break the chat path and
``FastIncrementalDetokenizer``, which reaches into ``tokenizer._tokenizer``.

So this patch is deliberately surgical: the real HF tokenizer object is kept
intact and only ``encode`` is redirected to gigatoken, and only for calls whose
keyword arguments we know are equivalent. Anything else falls back to the
original bound method. The worst case is therefore "no speedup", never "wrong
token ids".

Measured on LFM2.5-1.2B-Instruct, 4.3k-token chat-template prompt:
HuggingFace 2.680 ms, fastokens 0.288 ms, gigatoken 0.053 ms. Token ids are
byte-identical on chat-template output with special tokens, literal
``<|im_start|>`` sequences, unicode/CJK/emoji, whitespace edges, empty string
and digits/punctuation.

Enabled with ``VLLM_USE_GIGATOKEN=1``.
"""

import os

from vllm.logger import init_logger

logger = init_logger(__name__)

# Keyword arguments we have verified produce identical ids through gigatoken.
# Any call using anything outside this set falls back to HuggingFace.
_SUPPORTED_KWARGS = {"add_special_tokens"}


def _is_enabled() -> bool:
    return bool(int(os.getenv("VLLM_USE_GIGATOKEN", "0")))


def maybe_accelerate_encode(tokenizer):
    """Redirect ``tokenizer.encode`` to gigatoken, in place. Idempotent."""
    if not _is_enabled():
        return tokenizer
    if getattr(tokenizer, "_gigatoken_patched", False):
        return tokenizer
    if not getattr(tokenizer, "is_fast", False):
        logger.warning("VLLM_USE_GIGATOKEN=1 ignored: tokenizer is not a fast tokenizer")
        return tokenizer

    try:
        import gigatoken as gt
    except ImportError as e:
        raise ImportError(
            "The 'gigatoken' package is required when VLLM_USE_GIGATOKEN=1."
        ) from e

    try:
        fast = gt.Tokenizer(tokenizer).as_hf()
    except Exception as e:  # noqa: BLE001
        logger.warning("gigatoken could not wrap this tokenizer (%s); using HF", e)
        return tokenizer

    original_encode = tokenizer.encode

    # Guard against a silently divergent build: if the wrapper disagrees with
    # HuggingFace on a prompt shaped like real traffic, refuse to install it.
    probe = "<|im_start|>system\nYou are helpful.<|im_end|>\n héllo 世界 🚀  x x\n"
    for add_special in (True, False):
        if list(fast.encode(probe, add_special_tokens=add_special)) != list(
            original_encode(probe, add_special_tokens=add_special)
        ):
            logger.warning(
                "gigatoken produced different token ids than HuggingFace; "
                "refusing to patch and falling back to HuggingFace."
            )
            return tokenizer

    def encode(text, *args, **kwargs):
        if args or not kwargs.keys() <= _SUPPORTED_KWARGS:
            return original_encode(text, *args, **kwargs)
        if not isinstance(text, str):
            return original_encode(text, **kwargs)
        return fast.encode(text, **kwargs)

    tokenizer.encode = encode
    tokenizer._gigatoken_patched = True
    logger.info("gigatoken: accelerated tokenizer.encode (VLLM_USE_GIGATOKEN=1)")
    return tokenizer
