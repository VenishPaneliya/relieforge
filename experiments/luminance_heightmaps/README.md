# Experiments: luminance-based heightmaps (superseded)

These are the early iterations (`proc_relief.py` → `proc10.py`) from before the project moved to
AI depth estimation. They're kept to show how the approach developed. The current pipeline doesn't use them.

| Script | Idea tried |
|---|---|
| `proc_relief.py`, `proc_wm.py`, `proc3.py` | Detect the watermark with tophat/blackhat and inpaint it, then use brightness as the height |
| `proc2.py`, `proc4.py` | Flatten the watermark band, bilateral filter and local-contrast boost |
| `proc5.py`, `proc6.py` | Edge-preserving smoothing to get smooth ridges with crisp boundaries |
| `proc7.py` | Frequency separation (low / mid / high bands, weighted in mm) |
| `proc8.py`–`proc10.py` | First fusion of the **AI depth map** with luminance detail. This led to `scripts/gen_maps.py` |

**Main lesson:** brightness is not height. A dark groove can sit physically high. That's why the
final pipeline gets the macro form from Depth Anything V2 and uses the photo only for fine detail.
See [`docs/RELIEF_PLAYBOOK.md`](../../docs/RELIEF_PLAYBOOK.md).

These scripts expect `reference_img.jpeg`, `depth_raw.png` and `_wm_mask.png` in the current
working directory. They're kept as they originally ran.
