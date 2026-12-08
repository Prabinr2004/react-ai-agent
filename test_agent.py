import unittest
from unittest.mock import patch
from agent import ReActAgent
from tool_parser import extract_tool_calls


class AgentControlFlowTests(unittest.TestCase):
    def test_prompt_includes_current_utc_date(self):
        from datetime import datetime, timezone
        today = datetime.now(timezone.utc).date().isoformat()
        prompt = ReActAgent("test").get_system_prompt()
        self.assertIn("Current date (UTC): " + today, prompt)
        self.assertIn("preserve the publication dates", prompt)

    def test_tool_precedes_premature_final_answer(self):
        agent = ReActAgent("test")
        replies = [
            "Tool: get_recent_earthquakes\nArguments: {}\nFinal Answer: Could not retrieve data.",
            "Final Answer: Retrieved earthquake data.",
        ]
        with patch.object(agent, "call_openrouter", side_effect=replies), patch(
            "agent.execute_tool", return_value=({"success": True, "earthquakes": [{"magnitude": 4.0}]}, "")
        ) as execute:
            self.assertEqual(agent.run_agent("Show recent earthquakes"), "Retrieved earthquake data.")
            execute.assert_called_once()

    def test_plain_answer_finishes(self):
        agent = ReActAgent("test")
        with patch.object(agent, "call_openrouter", return_value="Here is the answer.") as llm:
            self.assertEqual(agent.run_agent("Explain supervised learning"), "Here is the answer.")
            self.assertEqual(llm.call_count, 1)

    def test_paper_search_without_tool_stops_after_retry(self):
        agent = ReActAgent("test")
        with patch.object(agent, "call_openrouter", return_value="Here are some papers.") as llm:
            self.assertIn("could not retrieve verified results", agent.run_agent("Find papers about machine learning"))
            self.assertEqual(llm.call_count, 2)

    def test_paper_search_retry_can_succeed(self):
        agent = ReActAgent("test")
        replies = ["Here are some papers.", 'Tool: search_arxiv\nArguments: {"query": "machine learning", "max_results": 3}', "Found three papers."]
        with patch.object(agent, "call_openrouter", side_effect=replies), patch(
            "agent.execute_tool", return_value=({"success": True, "papers": []}, "")
        ) as execute:
            self.assertEqual(agent.run_agent("Find papers about machine learning"), "Found three papers.")
            execute.assert_called_once()

    def test_markdown_tool_call(self):
        call, error = extract_tool_calls('**Tool:** search_arxiv\n**Arguments:** ```json\n{"query": "machine learning", "max_results": 3}\n```')
        self.assertFalse(error)
        self.assertEqual(call.arguments["max_results"], 3)

    def test_failed_required_tool_is_reported(self):
        agent = ReActAgent("test")
        with patch.object(agent, "call_openrouter", return_value="Tool: get_recent_earthquakes\nArguments: {}"), patch(
            "agent.execute_tool", return_value=({"success": False, "error": "timeout"}, "")
        ):
            self.assertIn("failed to retrieve data", agent.run_agent("Show recent earthquakes"))


if __name__ == "__main__":
    unittest.main()
