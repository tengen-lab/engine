"""UCI front end for elephantfish, which ships only an interactive prompt. Run it inside the elephantfish checkout."""
import sys

sys.path.insert(0, ".")
from elephantfish import Position, Searcher, initial, parse, render  # noqa: E402


def main() -> None:
    searcher, history = Searcher(), [Position(initial, 0)]
    for line in sys.stdin:
        words = line.split()
        if words == ["uci"]:
            print("id name elephantfish\nuciok", flush=True)
        elif words == ["isready"]:
            print("readyok", flush=True)
        elif words == ["ucinewgame"]:
            searcher = Searcher()
        elif words[:2] == ["position", "startpos"]:
            history = [Position(initial, 0)]
            for ply, move in enumerate(words[3:]):
                squares = parse(move[:2]), parse(move[2:])
                # The board always shows the side to move at the bottom.
                history.append(history[-1].move(squares if ply % 2 == 0 else tuple(254 - s for s in squares)))
        elif words[:2] == ["go", "depth"]:
            best = None
            for depth, move, _ in searcher.search(history[-1], history):
                best = move or best
                if depth >= int(words[2]):
                    break
            if best is not None and len(history) % 2 == 0:
                best = tuple(254 - s for s in best)
            print("bestmove", render(best[0]) + render(best[1]) if best else "(none)", flush=True)
        elif words == ["quit"]:
            return


if __name__ == "__main__":
    main()
