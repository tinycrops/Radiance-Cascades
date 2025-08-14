import argparse
import glob
import os

import imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def wrap_text(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont, width: int) -> str:
	words = text.split()
	lines = []
	cur = ""
	for w in words:
		trial = (cur + " " + w).strip()
		bbox = draw.textbbox((0, 0), trial, font=font)
		if bbox[2] <= width - 40:  # margins
			cur = trial
		else:
			lines.append(cur)
			cur = w
	if cur:
		lines.append(cur)
	return "\n".join(lines)


def render_slide(text: str, width: int, height: int) -> np.ndarray:
	img = Image.new("RGB", (width, height), color=(0, 0, 0))
	draw = ImageDraw.Draw(img)
	try:
		font_title = ImageFont.truetype("DejaVuSans.ttf", 28)
		font_body = ImageFont.truetype("DejaVuSans.ttf", 20)
	except Exception:
		font_title = ImageFont.load_default()
		font_body = ImageFont.load_default()

	lines = text.splitlines()
	title = lines[0].strip("# ") if lines else ""
	body = "\n".join(lines[1:]).strip()
	body = body.replace("- ", "• ")
	body = body.replace("`", "")

	# Title
	bbox_t = draw.textbbox((0, 0), title, font=font_title)
	tw = bbox_t[2] - bbox_t[0]
	th = bbox_t[3] - bbox_t[1]
	draw.text(((width - tw) // 2, 20), title, fill=(255, 255, 255), font=font_title)

	# Body
	wrapped = wrap_text(draw, body, font_body, width)
	draw.multiline_text((20, 80), wrapped, fill=(230, 230, 230), font=font_body, spacing=6)
	return np.asarray(img)


def main():
	p = argparse.ArgumentParser()
	p.add_argument("--src", type=str, default="course/lessons/*.md")
	p.add_argument("--out", type=str, default="course/videos/lesson_compilation.mp4")
	p.add_argument("--fps", type=int, default=30)
	p.add_argument("--width", type=int, default=960)
	p.add_argument("--height", type=int, default=540)
	p.add_argument("--frames-per-slide", type=int, default=180)
	args = p.parse_args()

	paths = sorted(glob.glob(args.src))
	writer = imageio.get_writer(args.out, fps=args.fps)
	try:
		for path in paths:
			with open(path, "r", encoding="utf-8") as f:
				text = f.read()
			for _ in range(args.frames-per-slide if hasattr(args, 'frames-per-slide') else args.frames_per_slide):
				frame = render_slide(text, args.width, args.height)
				writer.append_data(frame)
	finally:
		writer.close()
	print(f"Wrote {args.out}")


if __name__ == "__main__":
	main()
