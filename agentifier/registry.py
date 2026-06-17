from typing import Any, Dict

from agentifier.base_tool import BaseTool
from agentifier.global_state import GlobalState


class ToolRegistry:
    def __init__(self):
        self._tools: Dict[str, BaseTool] = {}

    def register(self, tool: BaseTool):
        self._tools[tool.name] = tool

    def get_api_definitions(self) -> list:
        return [tool.get_definition() for tool in self._tools.values()]

    def dispatch(self, tool_name: str, global_state: GlobalState, arguments: Dict[str, Any]) -> str:
        tool = self._tools.get(tool_name)
        if not tool:
            return f"Unknown tool: {tool_name}"
        return tool.execute(global_state, **arguments)