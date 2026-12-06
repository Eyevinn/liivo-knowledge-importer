"""Test helper: run the real importer entry point, but send embedding calls to a local stand-in for the provider
(its address is passed as LOCAL_PROVIDER_URL). Production code has no such override on purpose."""
import os
import sys

from importer import config
from importer.run import main

config.EMBEDDING_BASE_URLS["berget"] = os.environ["LOCAL_PROVIDER_URL"]

if __name__ == "__main__":
    sys.exit(main())
