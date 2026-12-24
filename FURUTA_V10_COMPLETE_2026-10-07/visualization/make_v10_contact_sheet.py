"""Create a four-frame inspection sheet from the V10 MuJoCo animation."""

from pathlib import Path
from PIL import Image, ImageDraw

root = Path(__file__).resolve().parent
source = root / "artifacts" / "v10_mujoco_demo.webp"
output = root / "artifacts" / "v10_mujoco_contact_sheet.png"
animation = Image.open(source)
frame_count = getattr(animation, "n_frames", 1)
indices = [0, min(70, frame_count - 1), min(140, frame_count - 1), frame_count - 1]
labels = ["Initial downward", "Swing-up / capture", "Centered balance", "End of episode"]
frames = []
for index, label in zip(indices, labels):
    animation.seek(index)
    frame = animation.convert("RGB").copy()
    draw = ImageDraw.Draw(frame)
    draw.rounded_rectangle((420, 440, 635, 476), radius=7, fill=(8, 13, 19))
    draw.text((432, 451), label, fill=(235, 240, 248))
    frames.append(frame)
sheet = Image.new("RGB", (1280, 960), (16, 20, 26))
for index, frame in enumerate(frames):
    sheet.paste(frame, ((index % 2) * 640, (index // 2) * 480))
sheet.save(output)
print(output)

