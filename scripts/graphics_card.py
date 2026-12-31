"""Picks the graphics card, on the Mac or on a Windows PC. Used by every script that renders."""
import bpy, sys

def use(sc):
    """Mac: Metal, exactly as before. PC: NVIDIA (OptiX, then CUDA), AMD (HIP) or Intel (oneAPI). Returns what was chosen."""
    pr = bpy.context.preferences.addons["cycles"].preferences; mac = sys.platform == "darwin"
    for kind in (("METAL",) if mac else ("OPTIX", "CUDA", "HIP", "ONEAPI")):
        try: pr.compute_device_type = kind
        except TypeError: continue                       # this Blender has no support for it
        pr.get_devices(); cards = [d for d in pr.devices if d.type == kind]
        if not cards: continue
        for d in pr.devices: d.use = mac or d in cards   # on a PC the processor would only slow the card down
        sc.cycles.device = "GPU"; name = f"{kind}: " + ", ".join(sorted({d.name for d in cards})); print("[gpu]", name, flush=True); return name
    sc.cycles.device = "CPU"; print("[gpu] NO GRAPHICS CARD FOUND. Rendering on the processor, which is very slow.", flush=True); return "CPU only"
