import json
import sys
from pathlib import Path

from . import check_openai_input_text, check_anthropic_input_text, reconcile_openai, reconcile_anthropic


def main(args):
    json_mode = bool(args and args[0] == "--json")
    if json_mode:
        args = args[1:]
    arities = {"openai-input": (1, None), "anthropic-input": (1, None), "openai-results": (2, 3), "anthropic-results": (2, 2)}
    if not args or args[0] not in arities or any(arg.startswith("-") for arg in args):
        print("usage: batch_file_check [--json] COMMAND FILE...", file=sys.stderr)
        return 2
    command, files = args[0], args[1:]
    minimum, maximum = arities[command]
    if len(files) < minimum or (maximum is not None and len(files) > maximum):
        print("usage: incorrect number of file arguments", file=sys.stderr)
        return 2
    contents = []
    for path in files:
        try:
            raw = Path(path).read_bytes()
            if not raw:
                raise ValueError("empty file")
            contents.append((raw.decode("utf-8"), len(raw)))
        except (OSError, ValueError) as exc:
            print(f"{path}: cannot read non-empty UTF-8 file: {exc}", file=sys.stderr)
            return 2
    summary = None
    if command.endswith("-input"):
        checker = check_openai_input_text if command == "openai-input" else check_anthropic_input_text
        findings = []
        for path, (text, size) in zip(files, contents):
            findings.extend(checker(text, path, size))
    elif command == "openai-results":
        findings, summary = reconcile_openai(contents[0][0], files[0], [(p, c[0]) for p, c in zip(files[1:], contents[1:])])
    else:
        findings, summary = reconcile_anthropic(contents[0][0], files[0], contents[1][0], files[1])
    counts = {"errors": sum(f["severity"] == "error" for f in findings), "warnings": sum(f["severity"] == "warning" for f in findings)}
    exit_code = int(counts["errors"] > 0)
    if json_mode:
        output = {"command": command, "findings": findings, "counts": counts, "exit_code": exit_code}
        output["files" if summary is None else "summary"] = files if summary is None else summary
        print(json.dumps(output, indent=2, ensure_ascii=True))
    else:
        for f in findings:
            line = f"{f['file']}:{f['location']} {f['check_id']} {f['severity']}: {f['message']}"
            print(line.encode(sys.stdout.encoding or 'utf-8', errors='backslashreplace').decode(sys.stdout.encoding or 'utf-8'))
        if summary is not None:
            print("summary: " + " ".join(f"{k}={v}" for k, v in summary.items()))
    return exit_code


def main_cli() -> int:
    return main(sys.argv[1:])


if __name__ == "__main__":
    sys.exit(main_cli())
