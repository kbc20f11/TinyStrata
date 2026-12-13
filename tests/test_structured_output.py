"""Regression cases for local JSON pointers and fenced model answers."""
import json
import unittest

from serve.structured import StructuredOutputError, prepare_format, validated_json


def check(schema):
    return prepare_format({"type": "json_schema", "json_schema": {
        "name": "report", "schema": schema}}, [])[1]


class StructuredOutput(unittest.TestCase):
    def test_fence_inside_value(self):
        _, validator = prepare_format({"type": "json_object"}, [])
        obj = {"code": '例\n```python\nprint("}")\n```', "end": "確認"}
        raw = json.dumps(obj, ensure_ascii=False)
        for wrapped in [raw, f"```json\n{raw}\n```", f"```\r\n{raw}\r\n  ```\r\n追記"]:
            self.assertEqual(json.loads(validated_json(wrapped, validator, "stop")), obj)
        for invalid in ['```json\n{"id":1,\n```', '```json\n{"id":1,"id":2}\n```']:
            with self.assertRaises(StructuredOutputError):
                validated_json(invalid, validator, "stop")
        with self.assertRaises(StructuredOutputError):
            validated_json(raw, validator, "length")

    def test_local_pointer_decodes_and_walks_arrays(self):
        targets = {"oneOf": [{"type": "object"}, {"type": "null"}]}
        for name, pointer in [("result", "result"), ("key one", "key%20one"),
                              ("記録/~", "%E8%A8%98%E9%8C%B2~1~0")]:
            root = {"$defs": {name: targets}, "$ref": f"#/$defs/{pointer}/oneOf/0"}
            self.assertEqual(validated_json('{"a":1}', check(root), "stop"), '{"a":1}')

    def test_invalid_refs_do_not_loosen_object_requirement(self):
        defs = {"a": [{"type": "object"}, {"type": "null"}], "b": {"$ref": "#/$defs/b"}}
        for pointer in ("#/$defs/b", "#/$defs/bad", "#/%FF", "https://example.com/",
                        *("#/$defs/a/" + i for i in ("00", "1", "2", "-1", "-0", "+0", "-", "０", ""))):
            with self.subTest(pointer=pointer), self.assertRaises(ValueError):
                check({"$defs": defs, "$ref": pointer})


if __name__ == "__main__":
    unittest.main()
