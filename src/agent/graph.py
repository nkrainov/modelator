from typing import Any

from langgraph.graph import END, START, StateGraph

from agent.llm import LLM
from agent.models import State
from agent.nodes.create_parts import create_parts
from agent.nodes.edit_part import create_modify_parts
from agent.nodes.join import create_merge_joints
from agent.nodes.to_mf import to_mf


class Starter:
    def __init__(
            self,
            llm: LLM
    ):
        graph_builder = StateGraph(State)

        graph_builder.add_node("create_parts", create_parts(llm))
        graph_builder.add_node("edit_parts", create_modify_parts(llm))
        graph_builder.add_node("join", create_merge_joints())
        graph_builder.add_node("to_mf", to_mf)

        graph_builder.add_edge(START, "create_parts")
        graph_builder.add_edge("create_parts", "edit_parts")
        graph_builder.add_edge("create_parts", "join")
        graph_builder.add_edge("join", "to_mf")
        graph_builder.add_edge("to_mf", END)


        self.graph = graph_builder.compile()


    def invoke(
            self,
            state: State
    ) -> dict[str, Any] | Any:

        try:
            return self.graph.invoke(state)

        except Exception as e:
            return {"error": str(e)}