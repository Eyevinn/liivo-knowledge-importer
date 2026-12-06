"""Entry point for the OSC Python job runner (it looks for main.py). The work is in importer/."""
import sys

from importer.run import main

if __name__ == "__main__":
    sys.exit(main())
