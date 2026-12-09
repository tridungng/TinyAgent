from __future__ import annotations
import urllib.request
import json
from dataclasses import dataclass

@dataclass
class Response:
    content: str = ""
    reasoning: str = ""
    tool_call: dict | None = None
    metadata: dict | None = None

@dataclass
class Step:
    thought: str | None = None
    action: dict | None = None
    observation: str | None = None
    answer: str | None = None
    metadata: dict | None = None


class Trajectory:
    def __init__(self) -> None:
        self.runs: list[dict] = []

    def initialize(self, query: str) -> None:
        self.runs.append({"query": query, "steps": []})

    def add(self, response: Response, observation: str | None = None) -> None:
        step = Step(
            thought=response.reasoning or "",
            metadata=response.metadata
        )

        if observation is not None:
            step.action = response.tool_call
            step.observation = observation
        else:
            step.answer = response.content


        self.runs[-1]["steps"].append(step)

class LLM:
    def __init__(
            self,
            model: str,
            base_url: str = "http://localhost:11434/v1",
            api_key: str = "no_key",
            think: bool = False,
    ):
        self.model = model
        self.base_url = base_url
        self.api_key = api_key
        self.think = think

    def generate(self, messages: list[dict], tools: list | None = None) -> Response:
        body = {
            "model": self.model,
            "messages": messages,
        }

        if tools:
            body["tools"] = tools
        if not self.think:
            body["reasoning_effort"] = "none"
        else:
            body["reasoning_effort"] = "medium"

        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(body).encode(),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
        )
        with urllib.request.urlopen(request) as response:
            data = json.loads(response.read())

        message = data["choices"][0]["message"]
        reasoning = message.get("reasoning") or message.get("reasoning_content")
        tool_calls = message.get("tool_calls")
        tool_call = tool_calls[0] if tool_calls else None
        metadata = {
            "model": data["model"],
            "prompt_tokens": data["usage"]["prompt_tokens"],
            "completion_tokens": data["usage"]["completion_tokens"],
        }

        return Response(
            content=message.get("content"),
            reasoning=reasoning,
            tool_call=tool_call,
            metadata=metadata
        )

class TinyAgent:
    def __int__(self, llm: LLM):
        self.llm = llm
        self.memory = None
        self.tools = None
        self.planner = None
        self.trajectory = Trajectory()

    def run(self, task: str) -> str:
        self.trajectory.initialize(task)
        return self._step(task)

    def _step(self, task: str) -> str:
        messages = [{"role": "user", "content": task}]
        response = self.llm.generate(messages)
        self.trajectory.add(response)
        return response.content

    def _execute_action(self, action: str) -> str | None:
        # Placeholder - will be implemented later
        return f"Executed action: {action}"