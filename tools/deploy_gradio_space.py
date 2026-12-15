"""Publish the inference Space: app files + the thesis modules it reuses.

The Space reuses src/model_trainer.py and src/perturbation_engine.py unchanged, so this
script copies them (and what they import) next to app.py instead of duplicating code.

    python tools/deploy_gradio_space.py --repo-id Gredss/indobert-clickbait-inference [--create]

Needs HF_TOKEN in the environment (write access). --create makes a free ZeroGPU Gradio Space.
"""
import argparse
import os
import shutil
import tempfile

from huggingface_hub import HfApi

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPACE_DIR = os.path.join(ROOT, "deploy", "gradio_space")
SRC_MODULES = ["config.py", "debug_logger.py", "model_trainer.py", "perturbation_engine.py"]
THESAURUS = os.path.join(ROOT, "dataset", "data", "dict.json")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo-id", required=True)
    ap.add_argument("--create", action="store_true", help="create the Space (ZeroGPU) if it does not exist")
    args = ap.parse_args()

    api = HfApi()
    if args.create:
        api.create_repo(args.repo_id, repo_type="space", space_sdk="gradio",
                        space_hardware="zero-a10g", exist_ok=True)

    with tempfile.TemporaryDirectory() as stage:
        for name in ("app.py", "requirements.txt", "README.md"):
            shutil.copy2(os.path.join(SPACE_DIR, name), stage)
        for name in SRC_MODULES:
            shutil.copy2(os.path.join(ROOT, "src", name), stage)
        os.makedirs(os.path.join(stage, "data"))
        shutil.copy2(THESAURUS, os.path.join(stage, "data", "dict.json"))
        api.upload_folder(folder_path=stage, repo_id=args.repo_id, repo_type="space",
                          commit_message="Deploy inference engine")
    print(f"Uploaded to https://huggingface.co/spaces/{args.repo_id}")


if __name__ == "__main__":
    main()
