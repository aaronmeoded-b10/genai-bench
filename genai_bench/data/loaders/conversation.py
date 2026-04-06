"""Loader for conversation-format JSONL datasets (OpenAI chat format).

Each line in the JSONL is expected to be a dict with at least a "messages" key,
and optionally "tools", "tool_choice", and "max_tokens".
"""

from typing import Any, Dict, List, Set

from genai_bench.data.loaders.base import DatasetFormat, DatasetLoader
from genai_bench.logging import init_logger

logger = init_logger(__name__)


class ConversationDatasetLoader(DatasetLoader):
    """
    Loads conversation-format JSONL datasets where each line is a complete
    OpenAI-format request dict with messages, tools, tool_choice, max_tokens.
    """

    supported_formats: Set[DatasetFormat] = {
        DatasetFormat.JSONL,
        DatasetFormat.JSON,
    }
    media_type = "Conversation"

    def _process_loaded_data(self, data: Any) -> List[Dict[str, Any]]:
        """Process loaded data: validate that each item has a 'messages' key."""
        if not isinstance(data, list):
            raise ValueError(
                f"Expected a list of conversation dicts, got {type(data)}"
            )

        conversations = []
        for i, item in enumerate(data):
            if not isinstance(item, dict):
                raise ValueError(
                    f"Item {i} is not a dict: {type(item)}. "
                    f"Each JSONL line must be a JSON object with a 'messages' key."
                )
            if "messages" not in item:
                raise ValueError(
                    f"Item {i} is missing 'messages' key. "
                    f"Available keys: {list(item.keys())}"
                )
            conversations.append(item)

        logger.info(
            f"Loaded {len(conversations)} conversations. "
            f"Sample keys: {list(conversations[0].keys()) if conversations else []}"
        )

        # Log stats about tools presence
        has_tools = sum(1 for c in conversations if "tools" in c)
        if has_tools:
            logger.info(
                f"  {has_tools}/{len(conversations)} conversations have tools defined."
            )

        return conversations
