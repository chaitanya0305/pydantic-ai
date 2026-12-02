from __future__ import annotations as _annotations

import os
import re
from typing import overload

from pydantic_ai import ModelProfile
from pydantic_ai.exceptions import UserError
from pydantic_ai.profiles import merge_profile
from pydantic_ai.profiles.openai import OpenAIJsonSchemaTransformer, OpenAIModelProfile
from pydantic_ai.profiles.qwen import qwen_model_profile

try:
    from openai import AsyncOpenAI
except ImportError as _import_error:
    raise ImportError(
        'Please install the `openai` package to use the Alibaba provider, '
        'you can use the `openai` optional group — `pip install "pydantic-ai-slim[openai]"`'
    ) from _import_error
else:
    from ._openai_compatible import (
        AsyncHTTPClient as _OpenAIHTTPClient,
        _OpenAISDKProvider,  # pyright: ignore[reportPrivateUsage]
    )


# Models that think unless the request sends `enable_thinking: false`, and models that always think.
# See https://www.alibabacloud.com/help/en/model-studio/deep-thinking.
_THINKS_BY_DEFAULT_RE = re.compile(r'qwen3\.[5-8]-(plus|flash|max)|qwq-|qvq-|.*-thinking')


class AlibabaProvider(_OpenAISDKProvider):
    """Provider for Alibaba Cloud Model Studio (DashScope) OpenAI-compatible API."""

    @property
    def name(self) -> str:
        return 'alibaba'

    @property
    def base_url(self) -> str:
        return self._base_url

    @property
    def client(self) -> AsyncOpenAI:
        return self._client

    @staticmethod
    def model_profile(model_name: str) -> ModelProfile | None:
        base_profile = qwen_model_profile(model_name)

        # Wrap/merge into OpenAIModelProfile.
        # Alibaba's compatible-mode Chat Completions API rejects OpenAI `type:file` content parts,
        # so document input must fail client-side with a clear UserError.
        openai_profile = merge_profile(
            OpenAIModelProfile(
                json_schema_transformer=OpenAIJsonSchemaTransformer,
                openai_chat_supports_document_input=False,
            ),
            base_profile,
            # DashScope documents that `tool_choice='required'` and forcing a named function aren't supported in
            # thinking mode, so an output tool's forced choice falls back to `'auto'` while the model thinks.
            # See https://www.alibabacloud.com/help/en/model-studio/qwen-api-via-openai-chat-completions.
            OpenAIModelProfile(
                supports_forced_tool_choice_with_thinking=False,
                thinking_enabled_by_default=bool(_THINKS_BY_DEFAULT_RE.match(model_name)),
            ),
        )

        # For Qwen Omni models, force URI audio input encoding
        if 'omni' in model_name.lower():
            openai_profile = merge_profile(openai_profile, OpenAIModelProfile(openai_chat_audio_input_encoding='uri'))

        return openai_profile

    @overload
    def __init__(self) -> None: ...

    @overload
    def __init__(self, *, api_key: str, base_url: str | None = None) -> None: ...

    @overload
    def __init__(self, *, api_key: str, base_url: str | None = None, http_client: _OpenAIHTTPClient) -> None: ...

    @overload
    def __init__(self, *, openai_client: AsyncOpenAI | None = None) -> None: ...

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        openai_client: AsyncOpenAI | None = None,
        http_client: _OpenAIHTTPClient | None = None,
    ) -> None:
        if openai_client is not None:
            self._client = openai_client
            self._base_url = str(openai_client.base_url)
        else:
            # NOTE: We support DASHSCOPE_API_KEY for compatibility with Alibaba's official docs.
            api_key = api_key or os.getenv('ALIBABA_API_KEY') or os.getenv('DASHSCOPE_API_KEY')
            if not api_key:
                raise UserError(
                    'Set the `ALIBABA_API_KEY` environment variable or pass it via '
                    '`AlibabaProvider(api_key=...)` to use the Alibaba provider.'
                )

            self._base_url = base_url or 'https://dashscope-intl.aliyuncs.com/compatible-mode/v1'

            self._client = self._create_openai_client(base_url=self._base_url, api_key=api_key, http_client=http_client)
