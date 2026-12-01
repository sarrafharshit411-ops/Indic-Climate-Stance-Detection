import argparse
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.submission import LABEL_FORMATS, MAX_BYTES, export, predictor


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    models = parser.add_mutually_exclusive_group()
    models.add_argument("--model-id", help="Use an explicit legacy GWSD checkpoint.")
    models.add_argument("--indic-model", default="best", help="Use best, character-svm, mbert, qwen-lora, or an Indic model ID.")
    parser.add_argument("--label-format", choices=LABEL_FORMATS, default="Submission")
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve():
        parser.error("Choose an output path separate from the input.")
    if args.model_id:
        classify = predictor(args.model_id)
    else:
        from backend.indic_release import choose
        classify = choose(args.indic_model)
    with args.input.open("rb") as source:
        data = export(source.read(MAX_BYTES + 1), classify, args.label_format)
    with tempfile.NamedTemporaryFile(dir=args.output.parent, delete=False) as temp:
        name = temp.name
        try:
            temp.write(data)
            temp.close()
            os.replace(name, args.output)
        finally:
            Path(name).unlink(missing_ok=True)


if __name__ == "__main__":
    main()
