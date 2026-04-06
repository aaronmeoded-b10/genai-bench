"""Sampler for conversation-format datasets (OpenAI chat format with tools)."""

import random
from typing import Any, Dict, List, Optional

from genai_bench.data.config import DatasetConfig
from genai_bench.logging import init_logger
from genai_bench.protocol import UserConversationRequest, UserRequest
from genai_bench.sampling.base import Sampler
from genai_bench.scenarios.base import Scenario

logger = init_logger(__name__)


class ConversationSampler(Sampler):
    """
    Sampler for conversation datasets where each item is a complete
    OpenAI-format request dict with messages, tools, tool_choice, max_tokens.

    Only supports dataset mode (no synthetic token shaping).
    """

    input_modality = "conversation"
    supported_tasks = {"conversation-to-text"}

    def __init__(
        self,
        tokenizer,
        model: str,
        output_modality: str,
        data: List[Dict[str, Any]],
        additional_request_params: Optional[Dict[str, Any]] = None,
        dataset_config: Optional[DatasetConfig] = None,
        **kwargs,
    ):
        super().__init__(
            tokenizer,
            model,
            output_modality,
            additional_request_params,
            dataset_config,
            **kwargs,
        )
        self.data = data
        if not data:
            raise ValueError("ConversationSampler requires non-empty conversation data")
        logger.info(
            f"ConversationSampler initialized with {len(data)} conversations"
        )

    def sample(self, scenario: Optional[Scenario] = None) -> UserRequest:
        """
        Sample a random conversation from the dataset and return a
        UserConversationRequest.

        Args:
            scenario: Ignored (conversation sampler always uses dataset mode).

        Returns:
            UserConversationRequest with full messages, tools, tool_choice.
        """
        conversation = random.choice(self.data)

        messages = conversation["messages"]
        max_tokens = conversation.get("max_tokens")
        tools = conversation.get("tools")
        tool_choice = conversation.get("tool_choice")

        # Merge any additional_request_params from CLI (e.g., temperature)
        # but let the conversation's own max_tokens take precedence
        additional_params = dict(self.additional_request_params)
        if max_tokens is not None:
            additional_params["max_tokens"] = max_tokens

        return UserConversationRequest(
            model=self.model,
            messages=messages,
            max_tokens=max_tokens,
            tools=tools,
            tool_choice=tool_choice,
            num_prefill_tokens=None,  # Unknown for real datasets
            additional_request_params=additional_params,
        )
