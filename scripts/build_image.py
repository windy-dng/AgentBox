"""Manual sandbox build. No action without explicit approval of package/image downloads."""

import argparse
import subprocess
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", default="agentbox-sandbox:latest")
    parser.add_argument(
        "--allow-downloads",
        action="store_true",
        help="Allow Docker to fetch the base image and software dependencies",
    )
    args = parser.parse_args()
    if not args.allow_downloads:
        parser.error(
            "Building may fetch the base image and packages. Review Dockerfile and requirements, then pass --allow-downloads if approved."
        )
    folder = Path(__file__).resolve().parents[1] / "sandbox_image"
    subprocess.run(["docker", "build", "-t", args.tag, str(folder)], check=True)


if __name__ == "__main__":
    main()
