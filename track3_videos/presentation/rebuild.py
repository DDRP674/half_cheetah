"""Rebuild presentation MP4s and looping GIFs from their archived source replays."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parent


def crop(window):
    return "crop=" + ":".join(map(str, window))


def video_filter(clip):
    crops = clip["crops"]
    if len(crops) == 1:
        graph = "[0:v]" + crop(crops[0])
        if "scale" in clip:
            graph += ",scale=" + ":".join(map(str, clip["scale"]))
    else:
        vertical = clip["stack"] == "vertical"
        padding = "iw:ih+8" if vertical else "iw+8:ih"
        join = "vstack" if vertical else "hstack"
        graph = (f"[0:v]split[a][b];[a]{crop(crops[0])},pad={padding}:0:0:color=0x142F31[l];"
                 f"[b]{crop(crops[1])}[r];[l][r]{join}=inputs=2")
    if clip["file"].endswith(".gif"):
        graph += (",fps=12.5,split[palin][frames];[palin]palettegen=max_colors=192:stats_mode=diff[pal];"
                  "[frames][pal]paletteuse=dither=bayer:bayer_scale=4")
    return graph + "[out]"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path, help="directory for rebuilt footage")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    clips = json.loads((ROOT / "clips.json").read_text())
    with TemporaryDirectory(dir=args.output_dir) as temp:
        for clip in clips:
            source = ROOT / clip["source"]
            if hashlib.sha256(source.read_bytes()).hexdigest() != clip["source_sha256"]:
                raise ValueError(f"Source checksum mismatch for {source}. Run git lfs pull.")
            target = Path(temp) / clip["file"]
            encoding = (["-loop", "0"] if target.suffix == ".gif" else
                        ["-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p",
                         "-movflags", "+faststart"])
            subprocess.run(["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
                            "-ss", str(clip["source_seek_seconds"]), "-i", str(source),
                            "-t", str(clip["duration_seconds"]), "-an", "-filter_complex", video_filter(clip),
                            "-map", "[out]", *encoding, str(target)], check=True)
        for clip in clips:
            (Path(temp) / clip["file"]).replace(args.output_dir / clip["file"])


if __name__ == "__main__":
    main()
