import sys

import bpy

root = bpy.path.abspath("//")

if root not in sys.path:
    sys.path.insert(0, root)
