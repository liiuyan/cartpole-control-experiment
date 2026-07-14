"""配置、依赖和报告元数据的标准库级静态自检。"""

from __future__ import annotations

import json
from pathlib import Path
import re
import tomllib
import unittest


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class FrameworkFileTests(unittest.TestCase):
    def test_all_json_files_parse(self) -> None:
        paths = sorted((PROJECT_ROOT / "configs").glob("*.json"))
        paths += sorted((PROJECT_ROOT / "state").glob("*.json"))
        paths += sorted((PROJECT_ROOT / "schemas").glob("*.json"))
        self.assertTrue(paths)
        for path in paths:
            with self.subTest(path=path.name):
                json.loads(path.read_text(encoding="utf-8"))

    def test_schema_ids_and_local_refs_resolve(self) -> None:
        schema_dir = PROJECT_ROOT / "schemas"
        payloads = {
            path: json.loads(path.read_text(encoding="utf-8"))
            for path in sorted(schema_dir.glob("*.json"))
        }
        ids = [payload.get("$id") for payload in payloads.values()]
        self.assertNotIn(None, ids)
        self.assertEqual(len(ids), len(set(ids)))

        def refs(value: object) -> list[str]:
            if isinstance(value, dict):
                found = [value["$ref"]] if isinstance(value.get("$ref"), str) else []
                for item in value.values():
                    found.extend(refs(item))
                return found
            if isinstance(value, list):
                found: list[str] = []
                for item in value:
                    found.extend(refs(item))
                return found
            return []

        for path, payload in payloads.items():
            for ref in refs(payload):
                external = ref.split("#", 1)[0]
                if external:
                    self.assertTrue(
                        (path.parent / external).is_file(),
                        f"无法解析 Schema $ref：{path.name} -> {ref}",
                    )

    def test_config_schema_paths_resolve(self) -> None:
        paths = sorted((PROJECT_ROOT / "configs").glob("*.json"))
        paths += sorted((PROJECT_ROOT / "state").glob("*.json"))
        for path in paths:
            payload = json.loads(path.read_text(encoding="utf-8"))
            self.assertTrue((path.parent / payload["$schema"]).resolve().is_file())

    def test_markdown_local_links_resolve(self) -> None:
        pattern = re.compile(r"\[[^\]]*\]\(([^)]+)\)")
        for path in sorted(PROJECT_ROOT.rglob("*.md")):
            for target in pattern.findall(path.read_text(encoding="utf-8")):
                if target.startswith(("http://", "https://", "#", "mailto:")):
                    continue
                local = target.split("#", 1)[0]
                if local:
                    self.assertTrue(
                        (path.parent / local).resolve().exists(),
                        f"无法解析 Markdown 链接：{path} -> {target}",
                    )

    def test_python_and_dependency_locks_match(self) -> None:
        pyproject = tomllib.loads(
            (PROJECT_ROOT / "pyproject.toml").read_text(encoding="utf-8")
        )
        self.assertEqual(pyproject["project"]["requires-python"], "==3.13.5")
        requirements = [
            line.strip()
            for line in (PROJECT_ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        ]
        self.assertEqual(pyproject["project"]["dependencies"], requirements)

    def test_report_identity_and_template_path_are_locked(self) -> None:
        metadata_path = PROJECT_ROOT / "configs/report_metadata.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        self.assertEqual(metadata["student_name"], "李厚言")
        self.assertEqual(metadata["student_id"], "24013443")
        self.assertEqual(metadata["class_name"], "智机试验2402")
        self.assertEqual(metadata["target_page_min"], 18)
        self.assertEqual(metadata["target_page_max"], 24)
        self.assertEqual(
            metadata["output_filename"],
            "任务1实验报告_基于强化学习的倒立摆控制_李厚言_24013443.docx",
        )
        output = (PROJECT_ROOT / metadata["output_path"]).resolve()
        self.assertEqual(output.parent, PROJECT_ROOT.parent)
        self.assertEqual(output.name, metadata["output_filename"])
        # 配置中的路径统一相对 cartpole_experiment 项目根解析。
        template = (PROJECT_ROOT / metadata["template_path"]).resolve()
        self.assertTrue(template.is_file(), f"模板不存在：{template}")

    def test_initial_project_state_requires_both_user_gates(self) -> None:
        state = json.loads(
            (PROJECT_ROOT / "state/project_state.json").read_text(encoding="utf-8")
        )
        if state["phase"] == "framework_ready":
            self.assertEqual(state["p01_execution_host"]["status"], "pending")
            self.assertEqual(state["p02_repository"]["status"], "pending")

    def test_result_directories_contain_no_experiment_artifacts(self) -> None:
        state = json.loads(
            (PROJECT_ROOT / "state/project_state.json").read_text(encoding="utf-8")
        )
        if state["phase"] != "framework_ready":
            self.skipTest("已进入实施阶段；正式产物由 G4 审计，不再要求结果目录为空")
        for name in ("raw", "evaluations", "summary", "figures", "media", "checkpoints"):
            directory = PROJECT_ROOT / "results" / name
            files = {path.name for path in directory.iterdir() if path.is_file()}
            self.assertLessEqual(files, {".gitkeep"})


if __name__ == "__main__":
    unittest.main()
