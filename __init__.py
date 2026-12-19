"""AssetSwap: replace any object in an image with your real asset (3D render, packshot, photo):
masked, occluded, blended, light-matched."""
from .nodes.match_light import NODE_CLASS_MAPPINGS as _ML, NODE_DISPLAY_NAME_MAPPINGS as _MLN

NODE_CLASS_MAPPINGS = {**_ML}
NODE_DISPLAY_NAME_MAPPINGS = {**_MLN}
__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
