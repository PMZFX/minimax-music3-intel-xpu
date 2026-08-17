import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from minimax_workflow import GenerationRequest, build_workflow, duration_plan, instrumental_structure
from web import app as web_app


class WorkflowTests(unittest.TestCase):
    def test_music_workflow_hides_models_and_stages_output(self):
        workflow = build_workflow(
            GenerationRequest(
                caption="ambient",
                lyrics="[Intro]\n(instrumental)",
                seconds=4,
                seed=7,
                output_prefix="demo",
            )
        )

        self.assertEqual(workflow["2"]["inputs"]["type"], "minimax")
        self.assertEqual(workflow["7"]["inputs"]["sampler_name"], "euler")
        self.assertEqual(workflow["9"]["inputs"]["filename_prefix"], "minimax_staging/demo")

    def test_duration_goal_adds_headroom_timeline_and_instrumental_sections(self):
        request = GenerationRequest(
            caption="ambient instrumental", lyrics="[Intro]\n(instrumental)", seconds=180,
            seed=7, instrumental=True, adherence="strong"
        )
        workflow = build_workflow(request)
        inputs = workflow["4"]["inputs"]

        self.assertEqual(inputs["max_duration"], 180)
        self.assertIn("finish naturally near 3:00", inputs["caption"])
        self.assertIn("[Development]", inputs["lyrics"])
        self.assertIn("[Outro]", inputs["lyrics"])

    def test_duration_guidance_can_be_disabled_for_legacy_maximum(self):
        request = GenerationRequest(
            caption="ambient", lyrics="[Intro]", seconds=20, seed=1, length_guidance=False
        )
        inputs = build_workflow(request)["4"]["inputs"]
        self.assertEqual(inputs["caption"], "ambient")
        self.assertEqual(inputs["max_duration"], 20)

    def test_duration_plan_is_capped_at_model_limit(self):
        plan = duration_plan(300, "relaxed")
        self.assertEqual(plan["max_duration"], 300)
        self.assertEqual(plan["timeline"][-1]["end"], 300)

    def test_vocal_balanced_mode_has_small_completion_headroom(self):
        plan = duration_plan(180, "balanced", instrumental=False)
        self.assertEqual(plan["max_duration"], 189)

    def test_instrumental_goal_is_an_exact_generation_ceiling(self):
        plan = duration_plan(180, "relaxed", instrumental=True)
        self.assertEqual(plan["max_duration"], 180)

    def test_instrumental_structure_has_each_planned_section(self):
        plan = duration_plan(60)
        structure = instrumental_structure(plan)
        self.assertEqual(structure.count("(instrumental)"), len(plan["timeline"]))

    def test_title_is_sanitized_for_comfyui(self):
        self.assertEqual(web_app.safe_title("  My / Track?!  "), "My_Track")


class SettingsAndOutputTests(unittest.TestCase):
    def test_default_output_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            missing = Path(directory) / "settings.json"
            with patch.object(web_app, "SETTINGS_PATH", missing):
                self.assertEqual(
                    web_app.load_settings().output_directory,
                    "/home/kato/Music/MiniMax_Music_3_Outputs",
                )

    def test_completed_audio_is_copied_to_setting(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            staging = root / "staging"
            output = root / "music"
            staging.mkdir()
            (staging / "song_00001.flac").write_bytes(b"audio")
            settings_path = root / "settings.json"
            settings_path.write_text(
                web_app.Settings(output_directory=str(output)).model_dump_json()
            )
            record = {
                "outputs": {
                    "9": {"audio": [{"filename": "song_00001.flac"}]}
                }
            }

            with (
                patch.object(web_app, "STAGING_DIRECTORY", staging),
                patch.object(web_app, "SETTINGS_PATH", settings_path),
            ):
                results = web_app.materialize_outputs("prompt", record)

            self.assertEqual((output / "song_00001.flac").read_bytes(), b"audio")
            self.assertEqual(results[0]["path"], str(output / "song_00001.flac"))

    def test_requested_ending_fade_is_applied_during_materialization(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            staging, output = root / "staging", root / "music"
            staging.mkdir()
            source = staging / "song_00001.flac"
            source.write_bytes(b"audio")
            settings_path = root / "settings.json"
            settings_path.write_text(web_app.Settings(output_directory=str(output)).model_dump_json())
            record = {"outputs": {"9": {"audio": [{"filename": source.name}]}}}
            web_app.OUTPUT_OPTIONS["fade-prompt"] = {"ending_fade": 3.0}

            with (
                patch.object(web_app, "STAGING_DIRECTORY", staging),
                patch.object(web_app, "SETTINGS_PATH", settings_path),
                patch.object(web_app, "copy_audio") as copy_audio,
            ):
                results = web_app.materialize_outputs("fade-prompt", record)

            copy_audio.assert_called_once_with(source, output / source.name, 3.0)
            self.assertEqual(results[0]["ending_fade"], 3.0)


class AssistantPromptTests(unittest.TestCase):
    def test_fill_refuses_to_overwrite_existing_field(self):
        body = web_app.AssistBody(task="caption", mode="fill", caption="keep me")
        with self.assertRaises(web_app.HTTPException) as caught:
            web_app.assist_prompt(body)
        self.assertEqual(caught.exception.status_code, 409)

    def test_instrumental_structure_prompt_includes_duration(self):
        body = web_app.AssistBody(
            task="structure", mode="fill", instrumental=True, target_seconds=180,
            lyrics="[Intro]\n(instrumental)\n\n[Outro]\n(instrumental)",
        )
        target, _system, prompt = web_app.assist_prompt(body)
        self.assertEqual(target, "lyrics")
        self.assertIn("Target duration: 180 seconds", prompt)
        self.assertIn("Instrumental: yes", prompt)


if __name__ == "__main__":
    unittest.main()
