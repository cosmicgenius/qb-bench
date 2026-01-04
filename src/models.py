import abc
import json
from typing import Literal, Any

from openai import OpenAI
from anthropic import Anthropic
from google import genai as google_genai
from google.genai import types as google_types
from together import Together


class LLMPlayer(abc.ABC):
    def __init__(self, model_name: str, verbose: bool = False):
        self.model_name = model_name
        self.verbose = verbose

    @abc.abstractmethod
    def next_action(
        self,
        tool_response: dict[str, Any] | None,
    ) -> tuple[Literal["fetch_more", "submit_answer"], str]:
        """
        Decides the next action based on the partial question text.
        tool_response is the response from the last tool call,
        If None, it means the attempt is just starting.

        Returns a tuple representing the tool call.
        The first element is the tool name, the second is the tool arguments (as a string).
        """
        pass

_MAX_OUTPUT_TOKENS = 2048

_FETCH_MORE_TOOL_NAME = "fetch_more"
_FETCH_MORE_DESCRIPTION = "Request more words of the question, up to the end of the question. If the question has been fully revealed, this tool will do nothing."
_FETCH_MORE_PARAM_N = "n"
_FETCH_MORE_PARAM_DESCRIPTION_N = "Number of words to fetch (e.g. 5, 10, 20)."

_SUBMIT_ANSWER_TOOL_NAME = "submit_answer"
_SUBMIT_ANSWER_DESCRIPTION = "Submit the final answer for the question."
_SUBMIT_ANSWER_PARAM_ANSWER = "answer"
_SUBMIT_ANSWER_PARAM_DESCRIPTION_ANSWER = "The predicted answer."

_SYSTEM_PROMPT = (
    "You are a quizbowl player. You are reading a question token by token. "
    "Your goal is to interrupt as early as possible with the correct answer. "
    "You can use 'fetch_more' to get more words or 'submit_answer' to guess. "
    "Make exactly one tool call per turn. You must use 'submit_answer' to submit your final answer. "
    "Do not respond with plain text. "
    "\n\n"
    "You will be graded first on the correctness of your answer, "
    "then on the number of words revealed (lower is better), and finally on the number of tool calls (lower is better)."
)

_USER_PROMPT = (
    "None of the question has been revealed yet. Start with 'fetch_more' with a small number (e.g. 5). "
)

class OpenAIPlayer(LLMPlayer):
    def __init__(self, model_name: str, verbose: bool = False):
        super().__init__(model_name, verbose)
        self.client = OpenAI()
        
        self.tools = [
            {
                "type": "function",
                "name": _FETCH_MORE_TOOL_NAME,
                "description": _FETCH_MORE_DESCRIPTION,
                "parameters": {
                    "type": "object",
                    "properties": {
                        _FETCH_MORE_PARAM_N: {"type": "integer", "description": _FETCH_MORE_PARAM_DESCRIPTION_N}
                    },
                    "required": [_FETCH_MORE_PARAM_N]
                }
            },
            {
                "type": "function",
                "name": _SUBMIT_ANSWER_TOOL_NAME,
                "description": _SUBMIT_ANSWER_DESCRIPTION,
                "parameters": {
                    "type": "object",
                    "properties": {
                        _SUBMIT_ANSWER_PARAM_ANSWER: {"type": "string", "description": _SUBMIT_ANSWER_PARAM_DESCRIPTION_ANSWER}
                    },
                    "required": [_SUBMIT_ANSWER_PARAM_ANSWER]
                }
            }
        ]
        self.messages = [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": _USER_PROMPT}
        ]

        self.last_tool_call_id = None
        

    def next_action(self, tool_response: dict[str, Any] | None) -> tuple[Literal["fetch_more", "submit_answer"], str]:
        if self.last_tool_call_id:
            assert tool_response
            self.messages.append({
                "type": "function_call_output",
                "call_id": self.last_tool_call_id,
                "output": json.dumps(tool_response),
            })

        if self.verbose:
            print(f"Sending messages to openai model {self.model_name}:\n{self.messages}")

        # type: ignore
        response = self.client.responses.create(
            model=self.model_name,
            tools=self.tools,
            input=self.messages,
            parallel_tool_calls=False,
            max_output_tokens=_MAX_OUTPUT_TOKENS,
        )
        self.messages += response.output

        if self.verbose:
            print(f"Received response from openai model {self.model_name}:\n{response.output}")

        for item in response.output:
            if item.type == "function_call":
                self.last_tool_call_id = item.call_id
                return item.name, item.arguments

        raise ValueError(f"No tool call found in response. Response: {response.output}")

class AnthropicPlayer(LLMPlayer):
    def __init__(self, model_name: str, verbose: bool = False):
        super().__init__(model_name, verbose)
        self.client = Anthropic()

        self.tools = [
            {
                "name": "fetch_more",
                "description": _FETCH_MORE_DESCRIPTION,
                "input_schema": {
                    "type": "object",
                    "properties": {
                        _FETCH_MORE_PARAM_N: {
                            "type": "integer",
                            "description": _FETCH_MORE_PARAM_DESCRIPTION_N
                        }
                    },
                    "required": [_FETCH_MORE_PARAM_N]
                }
            },
            {
                "name": "submit_answer",
                "description": _SUBMIT_ANSWER_DESCRIPTION,
                "input_schema": {
                    "type": "object",
                    "properties": {
                        _SUBMIT_ANSWER_PARAM_ANSWER: {
                            "type": "string",
                            "description": _SUBMIT_ANSWER_PARAM_DESCRIPTION_ANSWER
                        }
                    },
                    "required": [_SUBMIT_ANSWER_PARAM_ANSWER]
                }
            }
        ]

        # System prompt with cache_control for prompt caching
        self.system_prompt = [
            {
                "type": "text",
                "text": _SYSTEM_PROMPT,
                "cache_control": {"type": "ephemeral"}
            }
        ]

        self.messages: list[Any] = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": _USER_PROMPT,
                    }
                ]
            }
        ]

        self.last_tool_use_id = None

    def _messages_with_cache_control(self) -> list[Any]:
        """Return a copy of messages with cache_control on the last message's last content block."""
        if not self.messages:
            return []
        messages = self.messages[:-1] + [dict(self.messages[-1])]
        content = messages[-1].get("content")
        if isinstance(content, list) and content:
            messages[-1]["content"] = content[:-1] + [{**content[-1], "cache_control": {"type": "ephemeral"}}]

        if self.verbose:
            print(f"Sending messages to anthropic model {self.model_name}:\n{messages}")
        return messages

    def next_action(self, tool_response: dict[str, Any] | None) -> tuple[Literal["fetch_more", "submit_answer"], str]:
        if self.last_tool_use_id:
            assert tool_response is not None
            # Add the tool result as a user message
            # (https://platform.claude.com/docs/en/agents-and-tools/tool-use/implement-tool-use#handling-results-from-client-tools)
            self.messages.append({
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": self.last_tool_use_id,
                        "content": json.dumps(tool_response)
                    }
                ]
            })

        # type: ignore
        response = self.client.messages.create(
            model=self.model_name,
            tools=self.tools,
            tool_choice={"type": "any", "disable_parallel_tool_use": True},
            system=self.system_prompt,
            messages=self._messages_with_cache_control(),
            max_tokens=_MAX_OUTPUT_TOKENS,
        )
        self.messages.append({
            "role": "assistant",
            "content": response.content
        })

        if self.verbose:
            print(f"Received response from anthropic model {self.model_name}:\n{response}")

        # Find the tool_use block in the response
        for block in response.content:
            if block.type == "tool_use":
                self.last_tool_use_id = block.id
                return block.name, json.dumps(block.input)

        raise ValueError(f"No tool call found in response. Response: {response.content}")


class GeminiPlayer(LLMPlayer):
    def __init__(self, model_name: str, verbose: bool = False):
        super().__init__(model_name, verbose)

        self.client = google_genai.Client()

        tools = [
            {
                "name": _FETCH_MORE_TOOL_NAME,
                "description": _FETCH_MORE_DESCRIPTION,
                "parameters": {
                    "type": "object",
                    "properties": {
                        _FETCH_MORE_PARAM_N: {
                            "type": "integer",
                            "description": _FETCH_MORE_PARAM_DESCRIPTION_N
                        }
                    },
                    "required": [_FETCH_MORE_PARAM_N]
                }
            },
            {
                "name": _SUBMIT_ANSWER_TOOL_NAME,
                "description": _SUBMIT_ANSWER_DESCRIPTION,
                "parameters": {
                    "type": "object",
                    "properties": {
                        _SUBMIT_ANSWER_PARAM_ANSWER: {
                            "type": "string",
                            "description": _SUBMIT_ANSWER_PARAM_DESCRIPTION_ANSWER
                        }
                    },
                    "required": [_SUBMIT_ANSWER_PARAM_ANSWER]
                }
            }
        ]

        self.config = google_types.GenerateContentConfig(
            tools=[google_types.Tool(function_declarations=tools)],
            system_instruction=_SYSTEM_PROMPT,
        )

        self.messages = [
            google_types.Content(
                role="user", parts=[google_types.Part(text=_USER_PROMPT)]
            )
        ]

        self.last_tool_call_name = None

    def next_action(self, tool_response: dict[str, Any] | None) -> tuple[Literal["fetch_more", "submit_answer"], str]:
        if self.last_tool_call_name:
            assert tool_response
            self.messages.append(
                google_types.Content(
                    role="user",
                    parts=[google_types.Part.from_function_response(
                        name=self.last_tool_call_name,
                        response=tool_response,
                    )],
                )
            )

        if self.verbose:
            print(f"Sending messages to gemini model {self.model_name}:\n{self.messages}")

        response = self.client.models.generate_content(
            model=self.model_name,
            contents=self.messages, # type: ignore
            config=self.config,
        )

        assert response.candidates
        assert len(response.candidates) == 1
        assert response.candidates[0].content
        self.messages.append(response.candidates[0].content)

        assert response.candidates[0].content.parts
        for item in response.candidates[0].content.parts:
            if fn := item.function_call:
                assert fn.name in {"fetch_more", "submit_answer"}
                self.last_tool_call_name = fn.name
                return fn.name, json.dumps(fn.args)

        raise ValueError(f"No tool call found in response. Response: {response.candidates[0].content}")


class TogetherPlayer(LLMPlayer):
    def __init__(self, model_name: str, verbose: bool = False):
        super().__init__(model_name, verbose)
        self.client = Together()

        self.tools = [
            {
                "type": "function",
                "function": {
                    "name": "fetch_more",
                    "description": _FETCH_MORE_DESCRIPTION,
                    "parameters": {
                        "type": "object",
                        "properties": {
                            _FETCH_MORE_PARAM_N: {
                                "type": "integer",
                                "description": _FETCH_MORE_PARAM_DESCRIPTION_N
                            }
                        }
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "submit_answer",
                    "description": _SUBMIT_ANSWER_DESCRIPTION,
                    "parameters": {
                        "type": "object",
                        "properties": {
                            _SUBMIT_ANSWER_PARAM_ANSWER: {
                                "type": "string",
                                "description": _SUBMIT_ANSWER_PARAM_DESCRIPTION_ANSWER
                            }
                        }
                    }
                }
            }
        ]

        self.messages: list[Any] = [
            {
                "role": "system",
                "content": _SYSTEM_PROMPT
            },
            {
                "role": "user",
                "content": _USER_PROMPT
            }
        ]

        self.last_tool_call_id = None
        self.last_tool_call_name = None

    def next_action(self, tool_response: dict[str, Any] | None) -> tuple[Literal["fetch_more", "submit_answer"], str]:
        if self.last_tool_call_id:
            assert tool_response is not None
            assert self.last_tool_call_name
            self.messages.append({
                "tool_call_id": self.last_tool_call_id,
                "role": "tool",
                "name": self.last_tool_call_name,
                "content": json.dumps(tool_response),
            })

        if self.verbose:
            print(f"Sending messages to together model {self.model_name}:\n{self.messages}")

        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=self.messages,
            tools=self.tools,
            max_tokens=_MAX_OUTPUT_TOKENS,
        )

        assert hasattr(response, "choices")
        assert response.choices
        assert len(response.choices) == 1
        assert response.choices[0].message

        if self.verbose:
            print(f"Received response from together model {self.model_name}:\n{response.choices[0].message}")

        if len(response.choices[0].message.tool_calls) != 1:
            raise ValueError(f"Expected exactly one tool call in response. Response: {response.choices[0].message}")

        tool_call = response.choices[0].message.tool_calls[0]
        self.messages.append({
            "role": "assistant",
            "content": response.choices[0].message.content or "",
            "tool_calls": [tool_call.model_dump()]
        })

        self.last_tool_call_id = tool_call.id
        self.last_tool_call_name = tool_call.function.name

        return tool_call.function.name, tool_call.function.arguments