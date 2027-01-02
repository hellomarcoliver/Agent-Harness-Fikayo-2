import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from harness.tools import registry
from harness.tools.registry import Tool, ToolRegistry


class ToolRegistryDispatchTests(unittest.TestCase):
    def test_missing_required_argument_returns_clear_error(self):
        custom_registry = ToolRegistry()
        custom_registry.register(Tool(
            name="write",
            description="",
            function=lambda path, content: "",
            schema={
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["path", "content"],
            },
        ))

        result = custom_registry.dispatch("write", {"path": "notes/test.md"})

        self.assertEqual(
            result,
            "error: invalid arguments for write; missing required arguments: "
            "content; received keys: path",
        )

    def test_non_object_arguments_return_clear_error(self):
        custom_registry = ToolRegistry()
        custom_registry.register(Tool(
            name="write",
            description="",
            function=lambda path, content: "",
            schema={
                "type": "object",
                "properties": {},
                "required": [],
            },
        ))

        result = custom_registry.dispatch("write", ["path", "content"])

        self.assertEqual(
            result,
            "error: invalid arguments for write; expected object, got list",
        )


class FilesystemWriteTests(unittest.TestCase):
    def test_write_with_complete_arguments_writes_file(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            workspace = Path(temp_dir).resolve()
            with patch("harness.tools.filesystem.WORKSPACE", workspace):
                result = registry.dispatch(
                    "write",
                    {"path": "notes/test.md", "content": "hello\n"},
                )

                written = workspace.joinpath("notes/test.md").read_text()

        self.assertEqual(result, "wrote 6 bytes to notes/test.md")
        self.assertEqual(written, "hello\n")

    def test_write_missing_path_returns_clear_error(self):
        result = registry.dispatch("write", {"content": "hello"})

        self.assertEqual(
            result,
            "error: invalid arguments for write; missing required arguments: "
            "path; received keys: content",
        )

    def test_write_schema_describes_both_required_arguments(self):
        write_schema = next(
            schema
            for schema in registry.get_anthropic_schemas()
            if schema["name"] == "write"
        )
        properties = write_schema["input_schema"]["properties"]

        self.assertIn("description", properties["path"])
        self.assertIn("description", properties["content"])
        self.assertEqual(
            write_schema["input_schema"]["required"],
            ["path", "content"],
        )


if __name__ == "__main__":
    unittest.main()
