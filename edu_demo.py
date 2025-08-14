import argparse
import os
from typing import List, Optional

import imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def divisible_padding(arr: np.ndarray, block: int = 16) -> np.ndarray:
	h, w = arr.shape[:2]
	new_h = (h + block - 1) // block * block
	new_w = (w + block - 1) // block * block
	pad_h = new_h - h
	pad_w = new_w - w
	if pad_h == 0 and pad_w == 0:
		return arr
	if arr.ndim == 2:
		canvas = np.zeros((new_h, new_w), dtype=arr.dtype)
		canvas[:h, :w] = arr
		return canvas
	else:
		canvas = np.zeros((new_h, new_w, arr.shape[2]), dtype=arr.dtype)
		canvas[:h, :w, :] = arr
		return canvas


def pad_to_width(arr: np.ndarray, out_w: int) -> np.ndarray:
	h, w = arr.shape[:2]
	if w == out_w:
		return arr
	pad_total = out_w - w
	pad_left = pad_total // 2
	pad_right = pad_total - pad_left
	if arr.ndim == 2:
		canvas = np.zeros((h, out_w), dtype=arr.dtype)
		canvas[:, pad_left : pad_left + w] = arr
		return canvas
	else:
		canvas = np.zeros((h, out_w, arr.shape[2]), dtype=arr.dtype)
		canvas[:, pad_left : pad_left + w, :] = arr
		return canvas


def put_caption(frame: np.ndarray, text: str, bar: int = 40) -> np.ndarray:
	img = Image.fromarray(frame)
	draw = ImageDraw.Draw(img)
	w, h = img.size
	# top bar
	draw.rectangle([(0, 0), (w, bar)], fill=(0, 0, 0))
	# choose a font (fallback to default)
	try:
		font = ImageFont.truetype("DejaVuSans.ttf", 18)
	except Exception:
		font = ImageFont.load_default()
	# center text in the bar
	bbox = draw.textbbox((0, 0), text, font=font)
	text_w = bbox[2] - bbox[0]
	text_h = bbox[3] - bbox[1]
	x = (w - text_w) // 2
	y = (bar - text_h) // 2
	draw.text((x, y), text, fill=(255, 255, 255), font=font)
	return np.asarray(img)


def resize_to_height(frame: np.ndarray, target_h: int) -> np.ndarray:
	h, w = frame.shape[:2]
	scale = target_h / float(h)
	new_w = max(1, int(round(w * scale)))
	img = Image.fromarray(frame)
	img = img.resize((new_w, target_h), Image.BILINEAR)
	return np.asarray(img)


def read_clip(path: str, max_frames: Optional[int] = None) -> List[np.ndarray]:
	reader = imageio.get_reader(path)
	frames = []
	for i, fr in enumerate(reader):
		frames.append(fr)
		if max_frames is not None and len(frames) >= max_frames:
			break
	reader.close()
	return frames


def make_title_card(text: str, width: int, height: int, frames: int) -> List[np.ndarray]:
	cards = []
	for _ in range(frames):
		img = Image.new("RGB", (width, height), color=(0, 0, 0))
		draw = ImageDraw.Draw(img)
		try:
			font = ImageFont.truetype("DejaVuSans.ttf", 28)
		except Exception:
			font = ImageFont.load_default()
		w, h = img.size
		bbox = draw.textbbox((0, 0), text, font=font)
		text_w = bbox[2] - bbox[0]
		text_h = bbox[3] - bbox[1]
		draw.text(((w - text_w) // 2, (h - text_h) // 2), text, fill=(255, 255, 255), font=font)
		cards.append(np.asarray(img))
	return cards


def main():
	parser = argparse.ArgumentParser()
	parser.add_argument("--out", type=str, default="rc_educational_demo.mp4")
	parser.add_argument("--fps", type=int, default=30)
	parser.add_argument("--height", type=int, default=256)
	parser.add_argument("--width", type=int, default=640, help="output width (will be rounded up to multiple of 16)")
	parser.add_argument("--segments", type=int, default=4)
	parser.add_argument("--seg-frames", type=int, default=180, help="frames to take from each input video segment")
	parser.add_argument("--bw2d", type=str, default="cascades_demo_256.mp4")
	parser.add_argument("--rgb2d", type=str, default="cascades_st_rgb_256.mp4")
	parser.add_argument("--rgb2d_uncert", type=str, default="cascades_st_rgb_uncert.mp4")
	parser.add_argument("--bw3d", type=str, default="cascades_bw_3d_128.mp4")
	args = parser.parse_args()

	# Compute fixed output width (multiple of 16)
	out_w = ((args.width + 15) // 16) * 16

	# Decide which clips exist
	clips = []
	captions = []
	if os.path.exists(args.bw2d):
		clips.append(args.bw2d)
		captions.append("Coarse-to-fine residual refinement (2D scalar)")
	if os.path.exists(args.rgb2d_uncert):
		clips.append(args.rgb2d_uncert)
		captions.append("Uncertainty-gated early exit (RGB video)")
	elif os.path.exists(args.rgb2d):
		clips.append(args.rgb2d)
		captions.append("Spatiotemporal refinement (RGB video)")
	if os.path.exists(args.bw3d):
		clips.append(args.bw3d)
		captions.append("3D volume rendering (ray marching + cascades)")

	# Title and outro text
	title = "Radiance Cascades for ML: Multi-scale, Anytime, Adaptive Compute"
	outro = "Anytime inference • Uncertainty gating • Multi-res encoders • Distillation"

	writer = imageio.get_writer(args.out, fps=args.fps)
	try:
		# Start with title card
		title_card = make_title_card(title, out_w, args.height, frames=60)
		for fr in title_card:
			writer.append_data(divisible_padding(fr))

		# Loop through available clips
		for clip_path, cap in zip(clips, captions):
			frames = read_clip(clip_path, max_frames=args.seg_frames)
			if not frames:
				continue
			# Resize all frames to target height, pad to out_w, add caption to first few
			for i, fr in enumerate(frames):
				fr = resize_to_height(fr, args.height)
				fr = pad_to_width(fr, out_w)
				if i < 60:
					fr = put_caption(fr, cap)
				fr = divisible_padding(fr)
				writer.append_data(fr)

		# Outro card
		outro_card = make_title_card(outro, out_w, args.height, frames=60)
		for fr in outro_card:
			writer.append_data(divisible_padding(fr))
	finally:
		writer.close()
	print(f"Wrote {args.out}")


if __name__ == "__main__":
	main()
