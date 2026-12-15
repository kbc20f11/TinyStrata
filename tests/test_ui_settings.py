"""Shared settings page, model-specific controls and tool status."""
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import shutil
import subprocess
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

    def handle_data(self, data):
        self.tree.data(data)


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
            "settings-tools": "s-mcp s-ask-user s-visualization",
            "settings-connection": "api-key facts-api",
            "settings-about": "facts-engine facts-hw",
            "drawer": "s-thinking s-thinking-budget s-temp s-topp s-topk s-max s-seed s-share s-reset",
        }
        shared = self.nodes["view-settings"]
        for panel, fields in panels.items():
            with self.subTest(panel=panel):
                if panel != "drawer":
                    self.assertIn(self.nodes[panel], shared.iter())
                self.assertLessEqual(set(fields.split()), {e.get("id") for e in self.nodes[panel].iter()})
        self.assertNotIn(self.nodes["drawer"], shared.iter())
        self.assertIn(self.nodes["sampling-btn"], self.nodes["view-chat"].iter())
        self.assertIsNotNone(self.nodes["settings-about"].find(".//a[@href='https://github.com/kbc20f11/TinyStrata']"))
        for node in self.nodes["settings-about"].iter():
            self.assertNotIn(node.tag, {"input", "select", "textarea"})
            if node.get("id") == "update-auto":
                self.assertEqual(node.get("role"), "switch")
                self.assertEqual(node.get("aria-checked"), "true")
                self.assertIn(node, self.nodes["app-update"].iter())
                continue
            self.assertNotIn(node.get("role"), {"switch", "radio", "radiogroup"})

    def test_model_settings_name_matches_its_scope(self):
        labels = json.loads((WEB / "locales/ja.json").read_text(encoding="utf-8"))
        title = labels["drawer.title"]
        self.assertEqual(title, "モデル設定")
        button, drawer = self.nodes["sampling-btn"], self.nodes["drawer"]
        self.assertEqual("".join(button.itertext()).strip(), title)
        self.assertEqual(button.get("title"), title)
        self.assertEqual(button.get("aria-label"), title)
        self.assertEqual(drawer.get("aria-label"), title)
        self.assertEqual(drawer.find(".//span[@class='card-title']").text, title)
        self.assertIn(title, "".join(self.nodes["settings-chat"].itertext()))
        for key in ("drawer.saved", "drawer.noModel", "drawer.modelChanged"):
            self.assertIn(title, labels[key])

    def test_upstream_only_settings_are_absent(self):
        self.assertFalse({"s-esp", "esp-row", "theme-btn", "dark-toggle"}.intersection(self.nodes))
        sources = "\n".join((WEB / file).read_text(encoding="utf-8")
                            for file in ("index.html", "app.js", "locales/ja.json"))
        for obsolete in ("experimental_speed_projection", "projectionLoaded", "eng.cvec",
                         "models.description.gptoss", "docs/DETAILS.md", "実験的な速度補正"):
            self.assertNotIn(obsolete, sources)
        self.assertNotRegex(sources, r"\bomp\b")

    def test_settings_replaces_about_in_the_header(self):
        self.assertFalse({"settings-btn", "settings-dialog", "settings-close", "view-about",
                          "tab-btn-about"}.intersection(self.nodes))
        gear = self.nodes["tab-btn-settings"]
        page = self.nodes["view-settings"]
        self.assertIn(gear, self.page.find(".//header/nav[@role='tablist']").iter())
        self.assertIn(page, self.page.find(".//main").iter())
        self.assertEqual(gear.get("data-tab"), "settings")
        self.assertEqual(gear.get("aria-controls"), page.get("id"))
        self.assertEqual(page.get("role"), "tabpanel")
        self.assertEqual(page.get("aria-labelledby"), gear.get("id"))
        self.assertIsNotNone(gear.find(".//svg"))
        self.assertEqual("".join(gear.itertext()).strip(), "設定")
        self.assertFalse({"hidden", "inert", "disabled", "aria-haspopup"}.intersection(gear.attrib))

    def test_one_selected_category_and_six_accessible_sections(self):
        page = self.nodes["view-settings"]
        body = self.nodes["settings-body"]
        self.assertIn(body, page.iter())
        tabs = self.nodes["settings-tabs"]
        self.assertIn(tabs, page.iter())
        self.assertEqual(tabs.get("role"), "tablist")
        sections = ["general", "chat", "search", "tools", "connection", "about"]
        buttons = tabs.findall(".//*[@role='tab']")
        self.assertEqual([b.get("id") for b in buttons], ["settings-tab-" + s for s in sections])
        self.assertEqual(["".join(b.itertext()).strip() for b in buttons],
                         ["一般", "チャット", "ウェブ検索", "ツール", "接続", "情報"])
        for section, button in zip(sections, buttons):
            with self.subTest(section=section):
                panel = self.nodes["settings-" + section]
                self.assertIn(panel, body.iter())
                self.assertFalse({"hidden", "disabled"}.intersection(button.attrib))
                self.assertEqual(button.get("aria-controls"), panel.get("id"))
                self.assertEqual(panel.get("role"), "tabpanel")
                self.assertEqual(panel.get("aria-labelledby"), button.get("id"))
                selected = section == "general"
                self.assertEqual(button.get("aria-selected"), "true" if selected else "false")
                self.assertEqual(button.get("tabindex"), "0" if selected else "-1")
                self.assertEqual("hidden" not in panel.attrib, selected)

    def test_shared_settings_save_in_place_only(self):
        self.assertFalse({"settings-apply", "settings-cancel", "settings-stay"}.intersection(self.nodes))
        page = self.nodes["view-settings"]
        for field, role in (("settings-status", "status"), ("settings-error", "alert")):
            self.assertIn(self.nodes[field], page.iter())
            self.assertEqual(self.nodes[field].get("role"), role)
        self.assertIn(self.nodes["s-apply"], self.nodes["drawer"].iter())

    def test_search_key_deletion_requires_confirmation(self):
        confirmation = self.nodes["search-key-delete"]
        self.assertIn(confirmation, self.nodes["settings-search"].iter())
        self.assertIn("hidden", confirmation.attrib)
        self.assertIn("DDGS", "".join(confirmation.itertext()))
        for field in ("s-search-clear", "search-key-confirm", "search-key-keep"):
            button = self.nodes[field]
            self.assertEqual(button.tag, "button")
            self.assertEqual(button.get("type"), "button")
            self.assertEqual(button in confirmation.iter(), field != "s-search-clear")

    def test_settings_assets_loaded(self):
        scripts = [s.get("src").split("?")[0] for s in self.page.findall(".//script[@src]")]
        self.assertIn("web/model-preferences.js", scripts)
        self.assertIn("web/app.js", scripts)
        self.assertLess(scripts.index("web/model-preferences.js"), scripts.index("web/app.js"))
        styles = {e.get("href").split("?")[0] for e in self.page.findall(".//link[@rel='stylesheet']")}
        self.assertIn("web/settings.css", styles)
        for name in ("model-preferences.js", "settings.css"):
            self.assertTrue((WEB / name).is_file(), name)

    @unittest.skipUnless(shutil.which("node"), "Node.js is required for settings behaviour checks")
    def test_page_controls_and_saved_preferences(self):
        for script in ("ui-settings-page.cjs", "ui-mcp-settings.cjs", "ui-theme-mode.cjs", "ui-sampling-defaults.cjs"):
            with self.subTest(script=script):
                result = subprocess.run([shutil.which("node"), str(Path(__file__).with_name(script))],
                                        capture_output=True, text=True, encoding="utf-8", timeout=10)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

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
