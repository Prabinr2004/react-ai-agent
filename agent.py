"""
REACT AGENT CORE - The main ReAct agent loop

This is where the magic happens. The ReAct (Reasoning + Acting) loop is:

    1. SEND: Send messages + system prompt to LLM
    2. RECEIVE: Get LLM response (includes reasoning and maybe a tool call)
    3. PARSE: Extract tool name and arguments
    4. ACT: Execute the tool (make HTTP request, compute, etc.)
    5. OBSERVE: Get tool result back
    6. APPEND: Add tool call and result to messages
    7. LOOP: Go back to SEND until agent says it's done

WHY THIS LOOP WORKS:
- The agent can reason about what to do ("I need to check weather first")
- The agent decides to take actions (call tools)
- The agent sees the results and can decide what to do next
- This is more powerful than a simple prompt-response because:
  * Agent can use multiple tools in sequence
  * Agent can reason differently based on tool results
  * Agent gradually gathers information to solve complex problems

KEY INSIGHT:
The system prompt teaches the LLM HOW to use tools and WHEN to stop.
If the prompt is bad, the agent will behave badly (infinite loops, wrong tools, etc.)
"""

import requests
import json
import re
import time
from datetime import datetime, timezone
from typing import List, Dict, Any, Optional
from tool_parser import extract_tool_calls, execute_tool


class ReActAgent:
    """
    A ReAct agent that uses OpenRouter API.
    
    The agent maintains a messages list (conversation history) and:
    1. Sends it to OpenRouter
    2. Parses the response for tool calls
    3. Executes tools
    4. Appends results to messages
    5. Repeats until done
    """
    
    def __init__(self, api_key: str, model: str = "openrouter/auto"):
        """
        Initialize the ReAct agent.
        
        Args:
            api_key: OpenRouter API key
            model: Model to use (default: "openrouter/auto" which picks the best free model)
        """
        self.api_key = api_key
        self.model = model
        self.base_url = "https://openrouter.ai/api/v1/chat/completions"
        
        # This will be populated by run_agent()
        self.messages: List[Dict[str, str]] = []
        self.max_iterations = 5  # Bound model requests
        self.deadline = None
        self.iteration_count = 0
    
    def get_system_prompt(self) -> str:
        """
        Generate the system prompt that teaches the agent how to behave.
        
        WHY THIS PROMPT IS WRITTEN THIS WAY:
        
        1. TASK DEFINITION: Clear description of what we're asking for
           - Tells agent its role and goals
        
        2. TOOL INSTRUCTIONS: Exact format for tool calls
           - If format is vague, agent will output garbage
           - We use "Tool: <name>\nArguments: <json>" format
           - This is regex-parseable and LLMs are good at following formats
        
        3. STOPPING CONDITION: When to output final answer
           - If we don't tell agent to stop, it loops forever
           - "Final Answer:" is the stop signal
        
        4. REASONING REQUIREMENT: Always show thinking
           - Helps us debug what agent was thinking
           - Improves agent behavior (chain of thought)
        
        5. FAILURE HANDLING: What to do if tool fails
           - Agent should recover and try something else
           - Don't just repeat the same failed tool
        
        6. CONSTRAINTS: Safeguards
           - Max iterations (to prevent infinite loops)
           - Available tools list
        """
        
        from tools import get_tools_description
        
        return f"""You are a helpful AI assistant with access to tools.

Your job is to answer the user's question accurately using available tools.

Current date (UTC): {datetime.now(timezone.utc).date().isoformat()}.
Use this runtime date rather than your training-data cutoff when interpreting dates.
For arXiv results, preserve the publication dates and identifiers returned by the tool. Do not reject a result as future-dated unless its date is later than the current UTC date. Distinguish preprints from peer-reviewed publications.

IMPORTANT - You MUST follow this format EXACTLY:

To use a tool, format your response like this:
- Output only a tool call in this format:

Tool: <tool_name>
Arguments: {{"arg1": "value1", "arg2": "value2"}}

After you use a tool, I will give you the result. Then you can:
1. Use another tool if needed
2. Provide the Final Answer

When you have enough information to answer, output:

Final Answer: <your answer>

{get_tools_description()}

IMPORTANT CONSTRAINTS:
- Never include a Final Answer in the same response as a tool call.
- Use the appropriate tool for recent earthquakes and paper searches before answering.
- Never invent tool results.
- If a tool fails, try a different approach - don't repeat failed tools
- Answer concisely using actual tool results.
- Stop after you've answered the question (don't keep using tools)
- Maximum 5 model iterations per query.

Let's get started!"""
    
    def call_openrouter(self) -> str:
        """
        Send messages to OpenRouter and get a response.
        
        WHY THIS API CALL:
        - OpenRouter abstracts multiple models (Claude, GPT, Llama, etc.)
        - We use 'openrouter/auto' to get the best free model
        - The API returns text that may contain tool calls
        
        Returns:
            The assistant's response text
        
        Raises:
            Exception if API call fails
        """
        
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            # OpenRouter requires this header
            "HTTP-Referer": "https://github.com/user/react-agent",
            "X-Title": "ReAct Agent",
        }
        
        payload = {
            "model": self.model,
            "messages": self.messages,
            "temperature": 0.2,  # Consistent formatting
            "max_tokens": 1000,  # Limit response size
        }
        
        try:
            response = requests.post(
                self.base_url,
                headers=headers,
                json=payload,
                timeout=max(1, min(20, self.deadline - time.monotonic())) if self.deadline else 20
            )
            response.raise_for_status()
            
            data = response.json()
            return data['choices'][0]['message']['content']
        
        except requests.exceptions.RequestException as e:
            raise Exception(f"OpenRouter API error: {str(e)}")
        except KeyError as e:
            raise Exception(f"Unexpected API response format: {str(e)}")
    
    def run_agent(self, user_query: str) -> str:
        """Execute tools before answering; bound retries and request duration."""
        self.messages = [
            {"role": "system", "content": self.get_system_prompt()},
            {"role": "user", "content": user_query},
        ]
        self.iteration_count = 0
        self.deadline = time.monotonic() + 65
        query = user_query.lower()
        required_tool = None
        if "earthquake" in query and re.search(r"\b(recent|latest|today|show|find|list|current)\b", query):
            required_tool = "get_recent_earthquakes"
        elif ("paper" in query or "arxiv" in query) and re.search(r"\b(find|search|recent|latest|show|list)\b", query):
            required_tool = "search_arxiv"

        observed = set()
        attempted = set()
        format_retries = 0

        while self.iteration_count < self.max_iterations and time.monotonic() < self.deadline:
            self.iteration_count += 1
            print(f"--- ITERATION {self.iteration_count} ---", flush=True)
            try:
                response = self.call_openrouter()
            except Exception as exc:
                print(f"OpenRouter request failed: {exc}", flush=True)
                return "The AI service could not complete the request. Please try again."
            response = (response or "").strip()
            # Tool calls take priority over premature final answers.
            call, parse_error = extract_tool_calls(response)
            if parse_error:
                if format_retries >= 1:
                    return "I could not interpret the requested tool call. Please try again."
                format_retries += 1
                self.messages.extend([
                    {"role": "assistant", "content": response},
                    {"role": "user", "content": f"Invalid tool call: {parse_error}. Return one valid Tool and Arguments block."},
                ])
                continue
            if call:
                signature = (call.tool_name, json.dumps(call.arguments, sort_keys=True))
                if signature in attempted:
                    return "The same tool request was repeated without progress. Please try again."
                attempted.add(signature)
                if self.deadline - time.monotonic() < 14:
                    break
                print(f"Executing tool: {call.tool_name}", flush=True)
                result, error = execute_tool(call)
                if error:
                    result = {"success": False, "error": error}
                print(f"Tool Result: {json.dumps(result)}", flush=True)
                if isinstance(result, dict) and result.get("success") is True:
                    observed.add(call.tool_name)
                elif call.tool_name == required_tool:
                    return f"The {call.tool_name} tool failed to retrieve data. Please try again later."
                self.messages.extend([
                    {"role": "assistant", "content": f"Tool: {call.tool_name}\nArguments: {json.dumps(call.arguments)}"},
                    {"role": "user", "content": f"Tool Result:\n{json.dumps(result)}\nUse this actual result to answer. Do not invent data."},
                ])
                continue

            if required_tool and required_tool not in observed:
                if format_retries >= 1:
                    return "I could not retrieve verified results using the required tool. Please try again."
                format_retries += 1
                self.messages.extend([
                    {"role": "assistant", "content": response},
                    {"role": "user", "content": f"Use {required_tool} first. Return only Tool: and Arguments: with valid JSON."},
                ])
                continue
            if response:
                # Accept ordinary answers without an exact marker; do not loop.
                answer = re.sub(r"^\s*\*{0,2}Final Answer\s*:\s*\*{0,2}\s*", "", response, flags=re.I)
                return answer.strip() or "The AI returned an empty answer. Please try again."
            if format_retries >= 1:
                return "The AI returned no answer. Please try again."
            format_retries += 1
            self.messages.append({"role": "user", "content": "Return a concise answer or one valid tool call."})

        return "The request reached its processing limit. Please try a simpler question."


def create_agent(api_key: Optional[str] = None) -> ReActAgent:
    """
    Factory function to create an agent with an API key.
    
    The API key is obtained from (in priority order):
    1. .env file (loaded by main.py at startup)
    2. OPENROUTER_API_KEY environment variable
    3. Argument passed to this function
    
    WHY .env FIRST:
    - Standard practice for development
    - Keeps secrets out of shell history
    - Easy to manage multiple keys
    
    Args:
        api_key: OpenRouter API key (if None, will look for OPENROUTER_API_KEY env var)
    
    Returns:
        Initialized ReActAgent
    """
    
    if not api_key:
        import os
        api_key = os.environ.get("OPENROUTER_API_KEY")
        if not api_key:
            raise ValueError(
                "No API key provided and OPENROUTER_API_KEY not found in .env or environment. "
                "Setup instructions:\n"
                "  1. Copy .env.example to .env\n"
                "  2. Edit .env with your OpenRouter API key\n"
                "  3. Run: python3 main.py\n"
                "Get a free key at https://openrouter.ai"
            )
    
    return ReActAgent(api_key)


if __name__ == "__main__":
    # Test the agent
    # This assumes .env file is set up with OPENROUTER_API_KEY
    import os
    from pathlib import Path
    
    # Try to load from .env
    env_path = Path(".env")
    if env_path.exists():
        with open(env_path, "r") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    key, value = line.split("=", 1)
                    os.environ[key.strip()] = value.strip()
    
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        print("ERROR: OPENROUTER_API_KEY not found in .env or environment")
        print("Setup: Copy .env.example to .env and add your API key")
        exit(1)
    
    agent = create_agent(api_key)
    
    # Test query
    query = "What's the weather in Paris and what recent earthquakes happened?"
    answer = agent.run_agent(query)
    print(f"\nFinal Answer:\n{answer}")
