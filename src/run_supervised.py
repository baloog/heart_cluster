from utils.helpers import get_data_paths, ensure_dir
from src.phenotype_feature import build_phenotype_dataset
from src.supervised_models import train_and_evaluate
from src.preprocessing import TARGET_COL

def main():
    _, _, _, outputs_dir = get_data_paths()
    metrics_dir = outputs_dir / "metrics"
    ensure_dir(metrics_dir)

    # build_phenotype_dataset returns ONLY df
    df_pheno = build_phenotype_dataset()
    target_col = TARGET_COL

    baseline = train_and_evaluate(df_pheno, target_col, use_phenotype=False)
    pheno = train_and_evaluate(df_pheno, target_col, use_phenotype=True)

    print("\n===== BASELINE (no phenotype) =====")
    for model, res in baseline.items():
        print(f"\nModel: {model}")
        print("Accuracy:", res["accuracy"])
        print("ROC-AUC:", res["roc_auc"])
        print("Confusion Matrix:", res["confusion_matrix"])
        print(res["classification_report"])

    print("\n===== PHENOTYPE-AWARE (with phenotype_id) =====")
    for model, res in pheno.items():
        print(f"\nModel: {model}")
        print("Accuracy:", res["accuracy"])
        print("ROC-AUC:", res["roc_auc"])
        print("Confusion Matrix:", res["confusion_matrix"])
        print(res["classification_report"])

if __name__ == "__main__":
    main()
