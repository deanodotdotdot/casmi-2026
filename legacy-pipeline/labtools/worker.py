"""Fresh evaluator process: path/cache environment is set before numerical imports."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    from labtools.evaluate import evaluate
    request = json.loads(Path(sys.argv[1]).read_text())
    try:
        result = evaluate(request['experiment'], request['baseline'], request['suite'],
                          request['output'], request['input_root'], expected_manifest=request.get('prepared_manifest'))
    except (ValueError, KeyError, FileNotFoundError) as e:
        print(f'evaluation failed: {e}', file=sys.stderr)
        return 1
    return 0 if result['promotion']['status'] == 'passed' else 2


if __name__ == '__main__':
    sys.exit(main())
