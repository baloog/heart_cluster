from utils.helpers import set_seed, get_data_paths, ensure_dir
from src.preprocessing import run_preprocessing_pipeline
from src.clustering import run_all_algorithms
from src.evaluation import evaluate_all_solutions
from src.visualization import plot_pca_clusters, plot_tsne_clusters
from src.summarize_clusters import summarize_clusters

def main():
    set_seed(42)

    data_dir, raw_dir, processed_dir, outputs_dir = get_data_paths()
    figures_dir = outputs_dir / "figures"
    metrics_dir = outputs_dir / "metrics"
    summaries_dir = outputs_dir / "cluster_summaries"

    ensure_dir(processed_dir)
    ensure_dir(outputs_dir)
    ensure_dir(figures_dir)
    ensure_dir(metrics_dir)
    ensure_dir(summaries_dir)

    # 1) Preprocess
    X, y, df_clean = run_preprocessing_pipeline()

    # 2) Cluster
    solutions = run_all_algorithms(X, ks=(2, 3, 4, 5))

    # 3) Evaluate
    summary_df = evaluate_all_solutions(X, df_clean, solutions)
    summary_df.to_csv(metrics_dir / "clustering_metrics.csv", index=False)

    # 4) Visualize
    for (algo, k), labels in solutions.items():
        title = f"{algo.upper()} (k={k})" if k != -1 else algo.upper()
        plot_pca_clusters(X, labels, title, figures_dir / f"pca_{algo}_k{k}.png")
        plot_tsne_clusters(X, labels, title, figures_dir / f"tsne_{algo}_k{k}.png")

    # 5) Summaries
    for (algo, k), labels in solutions.items():
        summaries = summarize_clusters(df_clean, labels)
        # save summaries to txt
        for s in summaries:
            (summaries_dir / f"{algo}_k{k}_cluster_{s['cluster']}.txt").write_text(
                s["summary"], encoding="utf-8"
            )

    print("✅ Done. Check outputs/metrics, outputs/figures, outputs/cluster_summaries")

if __name__ == "__main__":
    main()
