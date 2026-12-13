"""Static contracts for common settings and per-model controls."""
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import unittest
from xml.etree.ElementTree import TreeBuilder

WEB = Path(__file__).resolve().parents[1] / "ui/web"


class Markup(HTMLParser):
    void = "area base br col embed hr img input link meta param source track wbr".split()

    def parse(self):
        self.tree = TreeBuilder()
        self.feed((WEB / "index.html").read_text(encoding="utf-8"))
        self.close()
        return self.tree.close()

    def handle_starttag(self, tag, attrs):
        self.tree.start(tag, dict(attrs))
        if tag in self.void:
            self.tree.end(tag)

    def handle_endtag(self, tag):
        if tag not in self.void:
            self.tree.end(tag)


class SettingsLayout(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.page = Markup().parse()
        cls.nodes = {e.get("id"): e for e in cls.page.iter() if "id" in e.attrib}

    def test_controls_have_unique_ids_and_belong_to_their_panel(self):
        self.assertEqual(len(self.nodes), len(self.page.findall(".//*[@id]")))
        panels = {
            "settings-general": "theme-options s-list",
            "settings-chat": "s-show s-math s-compact s-busy",
            "settings-search": "s-search-provider s-search-key s-search-clear s-search-concurrency",
            "settings-tools": "s-mcp",
            "settings-connection": "api-key facts-api",
            "drawer": "s-thinking s-thinking-budget s-temp s-topp s-topk s-max s-seed s-share s-reset",
        }
        for panel, fields in panels.items():
            with self.subTest(panel=panel):
                if panel != "drawer":
                    self.assertIn(self.nodes[panel], self.nodes["settings-dialog"].iter())
                self.assertLessEqual(set(fields.split()), {e.get("id") for e in self.nodes[panel].iter()})
        for node in self.nodes["view-about"].iter():
            self.assertNotIn(node.tag, {"input", "select", "textarea"})
            self.assertNotIn(node.get("role"), {"switch", "radio", "radiogroup"})

    def test_upstream_only_settings_are_absent(self):
        self.assertFalse({"s-esp", "esp-row", "theme-btn", "dark-toggle"}.intersection(self.nodes))
        sources = "\n".join((WEB / file).read_text(encoding="utf-8")
                            for file in ("index.html", "app.js", "locales/ja.json"))
        for obsolete in ("experimental_speed_projection", "projectionLoaded", "eng.cvec",
                         "models.description.gptoss", "docs/DETAILS.md", "実験的な速度補正"):
            self.assertNotIn(obsolete, sources)
        self.assertNotRegex(sources, r"\bomp\b")

    def test_gear_is_a_sibling_of_the_collapsible_history(self):
        rail = self.nodes["view-chat"].find(".//*[@id='sidebar']/..")
        gear = self.nodes["settings-btn"]
        # The collapsed and hidden states use the adjacent sibling CSS selector.
        sidebar = list(rail).index(self.nodes["sidebar"])
        self.assertIn(gear, rail)
        self.assertEqual(list(rail).index(gear), sidebar + 1)
        self.assertEqual(gear.get("aria-controls"), "settings-dialog")
        self.assertIsNotNone(gear.find(".//svg"))
        for node in (rail, gear):
            self.assertFalse({"hidden", "inert", "disabled"}.intersection(node.attrib))

    def test_settings_assets_loaded(self):
        scripts = [s.get("src").split("?")[0] for s in self.page.findall(".//script[@src]")]
        self.assertIn("web/model-preferences.js", scripts)
        self.assertIn("web/app.js", scripts)
        self.assertLess(scripts.index("web/model-preferences.js"), scripts.index("web/app.js"))
        styles = {e.get("href").split("?")[0] for e in self.page.findall(".//link[@rel='stylesheet']")}
        self.assertIn("web/settings.css", styles)
        for name in ("model-preferences.js", "settings.css"):
            self.assertTrue((WEB / name).is_file(), name)

    def test_japanese_interface_and_dynamic_messages(self):
        self.assertEqual(self.page.get("lang"), "ja")
        self.assertNotIn("lang", self.nodes)
        self.assertEqual(sorted(p.name for p in (WEB / "locales").glob("*.json")), ["ja.json"])
        catalog = json.loads((WEB / "locales/ja.json").read_text(encoding="utf-8"))
        for script in WEB.glob("*.js"):
            keys = re.findall(r'\btr\("([\w.-]+)"\s*[,)]', script.read_text(encoding="utf-8"))
            with self.subTest(script=script.name):
                self.assertEqual(sorted(k for k in keys if not catalog.get(k, "").strip()), [])


if __name__ == "__main__":
    unittest.main()
