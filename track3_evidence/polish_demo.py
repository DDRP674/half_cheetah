"""Add narration, reviewed captions and animated metric emphasis to the picture cut."""

import argparse
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

from matplotlib import get_data_path


DURATION = 58.4
CHAPTERS = (0, 11, 20.4, 29.4, 36.4, 43.4, 50.4, DURATION)
PALETTE = ("#FFC39E", "#8FDCE6", "#ABC4D1")
ASS_HEADER = """[Script Info]
ScriptType: v4.00+
PlayResX: 1600
PlayResY: 900
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,DejaVu Sans,28,&H00FFFFFF,&H00FFFFFF,&H00231810,&H00231810,0,0,0,0,100,100,0,0,1,1,0,2,30,30,9,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""


def timecode(seconds):
    cs = round(seconds * 100)
    return f"{cs//360000:d}:{cs//6000%60:02d}:{cs//100%60:02d}.{cs%100:02d}"


def event(start, end, text, layer=0):
    return f"Dialogue: {layer},{timecode(start)},{timecode(end)},Default,,0,0,0,,{text}"


def rect(x, y, w, h):
    return f"m {x} {y} l {x+w} {y} {x+w} {y+h} {x} {y+h} {x} {y}"


def drawing(x, y, path, color, animation=""):
    bgr = color[5:7] + color[3:5] + color[1:3]
    return rf"{{\an7\pos({x},{y})\bord0\shad0\1c&H{bgr}&{animation}\p1}}{path}{{\p0}}"


def highlight(start, end, bounds, color):
    x, y, right, bottom = bounds
    w, h = right - x, bottom - y
    stroke = 3
    ring = " ".join((
        rect(0, 0, w, stroke), rect(0, h - stroke, w, stroke),
        rect(0, stroke, stroke, h - 2 * stroke),
        rect(w - stroke, stroke, stroke, h - 2 * stroke),
    ))
    reveal = rf"\fad(100,170)\clip({x},{y},{x+1},{bottom})\t(0,240,\clip({x},{y},{right},{bottom}))"
    return event(start, end, drawing(x, y, ring, color, reveal))


def motion_events():
    accents = (
        (0, 1.35, PALETTE[0], ((994, 17, 1569, 58),)),
        (4.65, 5.84, PALETTE[0], ((272, 166, 451, 242), (1050, 166, 1235, 242))),
        (5.84, 6.99, PALETTE[0], ((507, 166, 778, 242), (1282, 166, 1565, 242))),
        (6.99, 8.03, PALETTE[0], ((41, 166, 254, 242), (817, 166, 1026, 242), (25, 826, 852, 862))),
        (8.03, 10.88, PALETTE[0], ((40, 767, 775, 811), (822, 767, 1556, 811))),
        (11.16, 12.55, PALETTE[1], ((45, 228, 283, 313), (823, 228, 1061, 313))),
        (12.55, 14.55, PALETTE[1], ((44, 774, 438, 827),)),
        (15.95, 19.91, PALETTE[1], ((907, 774, 1548, 827),)),
    )
    return [highlight(start, end, box, color)
            for start, end, color, boxes in accents for box in boxes]


def progress_events():
    left, right, y, height, spacing = 64, 1536, 828, 3, 4
    output = []
    for index, (start, end) in enumerate(zip(CHAPTERS, CHAPTERS[1:])):
        x = round(left + start / DURATION * (right - left))
        end_x = round(left + end / DURATION * (right - left)) - spacing
        width = end_x - x
        shape = rect(0, 0, width, height)
        color = PALETTE[min(index, 2)]
        output.append(event(0, DURATION, drawing(x, y, shape, "#283A49")))
        reveal = rf"\clip({x},{y},{x+1},{y+height})\t(0,{round((end-start)*1000)},\clip({x},{y},{end_x},{y+height}))"
        output.append(event(start, end, drawing(x, y, shape, color, reveal), layer=1))
        if end < DURATION:
            output.append(event(end, DURATION, drawing(x, y, shape, color), layer=1))
    return output


def subtitle_events(path):
    def seconds(stamp):
        hours, minutes, sec = stamp.replace(",", ".").split(":")
        return int(hours) * 3600 + int(minutes) * 60 + float(sec)

    output, last_end = [], 0
    for cue in re.split(r"\n\s*\n", path.read_text(encoding="utf-8").strip()):
        _, timing, *lines = cue.splitlines()
        start, end = map(seconds, timing.split(" --> "))
        assert last_end <= start < end <= DURATION and 1 <= len(lines) <= 2
        output.append(event(start, end, r"\N".join(lines), layer=2))
        last_end = end
    return output


def render(picture, narration, subtitles, output):
    with TemporaryDirectory(prefix="track3-polish-") as temporary:
        work = Path(temporary)
        (work / "motion.ass").write_text(ASS_HEADER + "\n".join(motion_events()) + "\n", encoding="utf-8")
        captions = progress_events() + subtitle_events(subtitles)
        (work / "captions.ass").write_text(ASS_HEADER + "\n".join(captions) + "\n", encoding="utf-8")
        fonts = Path(get_data_path()) / "fonts/ttf"
        filters = ("ass=motion.ass,scale=1472:828:flags=lanczos,"
                   "pad=1600:900:64:0:color=0x101823,setsar=1,"
                   f"ass=captions.ass:fontsdir={fonts},format=yuv420p")
        subprocess.run([
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(picture.resolve()),
            "-i", str(narration.resolve()), "-map", "0:v:0", "-map", "1:a:0", "-vf", filters,
            "-c:v", "libx264", "-crf", "19", "-preset", "fast", "-threads", "4", "-g", "20",
            "-c:a", "aac", "-b:a", "144k", "-ar", "48000", "-metadata", "title=Torso Stability in HalfCheetah",
            "-metadata:s:a:0", "language=eng", "-movflags", "+faststart", "-t", str(DURATION),
            str(output.resolve()),
        ], cwd=work, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("picture", "narration", "subtitles", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    render(args.picture, args.narration, args.subtitles, args.output)
