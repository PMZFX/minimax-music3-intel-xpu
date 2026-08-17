import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from minimax_workflow import GenerationRequest, build_workflow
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


if __name__ == "__main__":
    unittest.main()

