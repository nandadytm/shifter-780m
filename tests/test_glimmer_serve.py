import json
import unittest
from shifter_serve.output import GlimmerParser, parse_atem_tool_calls


class TestGlimmerServe(unittest.TestCase):
    def test_streaming_reasoning_and_content(self):
        p = GlimmerParser()
        raw = " to=self<|message|>Let me think... 2+2=4.<|eom|><|start|>assistant<|message|>The answer is 4.<|eot|>"
        events = []
        # Feed 3 chars at a time to stress-test split tags
        for i in range(0, len(raw), 3):
            events.extend(p.feed(raw[i:i+3]))
        events.extend(p.finalize())
        self.assertEqual(p.reasoning, "Let me think... 2+2=4.")
        self.assertEqual(p.content, "The answer is 4.")
        self.assertEqual(p.calls, [])
        r_stream = "".join(t for k, t in events if k == "reasoning")
        c_stream = "".join(t for k, t in events if k == "content")
        self.assertEqual(r_stream, p.reasoning)
        self.assertEqual(c_stream, p.content)

    def test_atem_tool_call_parsing_and_string_coercion(self):
        tools = [{
            "type": "function",
            "function": {
                "name": "read_file",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "limit": {"type": "integer"},
                    },
                },
            },
        }]
        p = GlimmerParser(tools=tools)
        raw = (
            " to=self<|message|>Need to read config.<|eom|>"
            "<|start|>assistant to=read_file<|message|>"
            '<atem:function_calls>\n'
            '<atem:invoke name="read_file">\n'
            '<atem:parameter name="path">42</atem:parameter>\n'
            '<atem:parameter name="limit">100</atem:parameter>\n'
            '</atem:invoke>\n'
            '</atem:function_calls><|eot|>'
        )
        for i in range(0, len(raw), 5):
            p.feed(raw[i:i+5])
        p.finalize()
        self.assertEqual(p.reasoning, "Need to read config.")
        self.assertEqual(len(p.calls), 1)
        fn = p.calls[0]["function"]
        self.assertEqual(fn["name"], "read_file")
        args = json.loads(fn["arguments"])
        self.assertEqual(args["path"], "42")   # kept as string per schema!
        self.assertEqual(args["limit"], 100)   # parsed as int!


if __name__ == "__main__":
    unittest.main()
