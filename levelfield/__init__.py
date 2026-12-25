"""LevelField: semi-supervised, level-aware spine segmentation in sagittal MRI (SPIDER).

One 2D network per slice, one coordinate field per patient. See README.md for the method;
``anatomy`` holds the class layout, ``models`` the network and the field, ``training``,
``evaluation``, ``inference`` and ``cli`` the pipeline around them.
"""

__version__ = "4.0.0"
