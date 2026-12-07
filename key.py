#!/usr/bin/env python3
"""
Keurimseun Yuporia (KeY) - launcher.

    python key.py                 start the game (title screen)
    python key.py --fullscreen    start fullscreen
    python key.py --help          all options

Requires Python 3.10+ and pygame 2.x   (pip install pygame)
"""
import sys

if sys.version_info < (3, 8):
    sys.exit('KeY needs Python 3.8 or newer (3.10 recommended).')

try:
    import pygame  # noqa: F401
except ImportError:
    sys.exit('pygame is not installed.  Run:  pip install pygame')

from keygame.app import main

if __name__ == '__main__':
    main()
