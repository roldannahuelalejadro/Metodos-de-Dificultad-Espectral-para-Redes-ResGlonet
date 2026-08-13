"""Small training entrypoint for the reduced modern architecture.

Run from the repository root with:

    python -m modern_multiglonet.train --steps 200
"""

from __future__ import annotations

import argparse

from modern_multiglonet.experiments.spectral_splitter import build_experiment


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a modern MultiGLOnet experiment.")
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--generator", choices=("resglonet", "mlp"), default="resglonet")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    trainer = build_experiment(
        seed=args.seed,
        batch_size=args.batch_size,
        device=args.device,
        generator_type=args.generator,
    )

    history = trainer.fit(args.steps)
    print(f"finished steps={args.steps} final_loss={history[-1]:.6f}")


if __name__ == "__main__":
    main()
