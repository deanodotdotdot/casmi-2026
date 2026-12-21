"""Fresh process, private caches configured before importing a stage producer."""
import importlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def main():
    request = json.loads(Path(sys.argv[1]).read_text())
    module, function = request['producer'].split(':')
    getattr(importlib.import_module(module), function)(request)


if __name__ == '__main__':
    main()
