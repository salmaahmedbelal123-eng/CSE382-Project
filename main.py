"""Command line entry point.

    python main.py analyze               dataset summary (cleaning and split)
    python main.py analyze --figures     same, and save the EDA figures in outputs/eda/
    python main.py cluster               run the whole clustering task
    python main.py cluster --model-only  only rebuild the clustering model from the saved best settings

The other steps are run with python -m (see README.md).
"""
import argparse


def main():
    parser = argparse.ArgumentParser(description="CSE382 City Hotel (H2) project")
    commands = parser.add_subparsers(dest="command", required=True)

    analyze = commands.add_parser("analyze", help="dataset information and EDA")
    analyze.add_argument("--figures", action="store_true", help="also save the EDA figures")

    cluster = commands.add_parser("cluster", help="clustering (K-Means, Agglomerative, DBSCAN)")
    cluster.add_argument("--model-only", action="store_true",
                         help="only rebuild artifacts/clustering_model.joblib")

    args = parser.parse_args()

    if args.command == "analyze":
        from src.data.analyze import run
        run(make_figures=args.figures)
    elif args.command == "cluster" and args.model_only:
        from src.clustering.save_model import main as save_clustering_model
        save_clustering_model()
    else:
        from src.clustering.run import main as run_clustering
        run_clustering()


if __name__ == "__main__":
    main()
