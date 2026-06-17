from dataclasses import dataclass

from abc import ABC, abstractmethod
from typing import Any, Dict

from agentifier.global_state import GlobalState

class BaseTool(ABC):
    """Abstract tool that provides its own API definition and execution."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Unique function name used in API calls."""
        ...

    @property
    @abstractmethod
    def description(self) -> str:
        """Natural language description for the model."""
        ...

    @property
    @abstractmethod
    def parameters(self) -> Dict[str, Any]:
        """JSON Schema for the function's parameters."""
        ...

    def get_definition(self) -> Dict[str, Any]:
        """Return the complete API tool definition."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }

    @abstractmethod
    def execute(self, global_state: GlobalState, **kwargs) -> str:
        """Run the tool, optionally modifying global_state. Return a result string."""
        ...