"""Try the project on your own recipe: diet, calorie level and similar recipes. Needs phases 1 to 9.

    python scripts/try_recipe.py                                      asks for every input, one recipe after another
    python scripts/try_recipe.py "chicken breast, rice, onion"        ingredients on the command line
    python scripts/try_recipe.py "tofu, rice" --minutes 20 --steps 5 --diet vegan --calories low"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding="utf-8")
from src import demo


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ingredients", nargs="?")
    ap.add_argument("--minutes", type=int, default=30)
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--diet", choices=list(demo.ALLOWED), default="any")
    ap.add_argument("--calories", choices=demo.CALORIES, default="any")
    a = ap.parse_args()
    if a.ingredients is None:
        demo.interactive(lambda t: print(t.to_string(index=False)))
        return
    table = demo.run(a.ingredients, a.minutes, a.steps, a.diet, a.calories)
    if table is None:
        sys.exit(1)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
