"""Exports the chosen text layout as the final cover. Run after cover_text.py:  python3 scripts/export_final.py [B]"""
import sys
from pathlib import Path
from PIL import Image, ImageCms
R = Path(__file__).resolve().parent.parent/"renders"
im = Image.open(R/f"cover_text_{(sys.argv[1:] or ['B'])[0]}.png").convert("RGB")
icc = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
im.save(R/"cover_final.png", icc_profile=icc, optimize=True)
im.save(R/"cover_final.jpg", quality=96, subsampling=0, icc_profile=icc, optimize=True)
