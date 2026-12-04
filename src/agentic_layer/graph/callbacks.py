import time
from typing import Any, Dict, List, Optional, Union
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import BaseMessage
from langchain_core.outputs import LLMResult

class ObservableAgentCallbackHandler(BaseCallbackHandler):
    """
    A custom callback handler that prints LLM activity in a format 
    optimized for real-time frontend observability.
    """
    
    def on_llm_start(
        self, serialized: Dict[str, Any], prompts: List[str], **kwargs: Any
    ) -> None:
        model_name = kwargs.get("invocation_params", {}).get("model_name", "LLM")
        print(f"\n[LLM_START] Provider: {model_name} | Initiating reasoning...")

    def on_llm_new_token(self, token: str, **kwargs: Any) -> None:
        # If we wanted to stream tokens directly to logs, we could, 
        # but for tribunal logs, we usually want chunks or status updates.
        pass

    def on_llm_end(self, response: LLMResult, **kwargs: Any) -> None:
        print(f"[LLM_END] Analysis complete. Generated {len(response.generations[0])} response(s).")

    def on_tool_start(
        self, serialized: Dict[str, Any], input_str: str, **kwargs: Any
    ) -> None:
        tool_name = serialized.get("name", "Unknown Tool")
        print(f"\n[TOOL_START] Executing: {tool_name}")
        print(f"[TOOL_INPUT] {input_str[:200]}{'...' if len(input_str) > 200 else ''}")

    def on_tool_end(self, output: str, **kwargs: Any) -> None:
        print(f"[TOOL_END] Execution finished.")

    def on_chain_start(
        self, serialized: Dict[str, Any] | None, inputs: Dict[str, Any] | None, **kwargs: Any
    ) -> None:
        serialized = serialized or {}
        name = serialized.get("name") or "Workflow"
        if "supervisor" in name.lower() or "agent" in name.lower():
            print(f"\n[NODE_START] Transitioning to: {name}")

    def on_chain_end(self, outputs: Dict[str, Any], **kwargs: Any) -> None:
        pass

    def on_agent_action(self, action: Any, **kwargs: Any) -> None:
        print(f"\n[AGENT_ACTION] {action.tool} -> {action.tool_input}")

    def on_agent_finish(self, finish: Any, **kwargs: Any) -> None:
        print(f"\n[AGENT_FINISH] Logic converged.")
