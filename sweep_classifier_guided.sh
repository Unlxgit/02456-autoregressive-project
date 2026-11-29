set -euo pipefail

learning_rates=(0.01 0.001 0.003)
epochs=25
sweep_dir="runs/classifier_guided_sweep_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$sweep_dir"

for lr in "${learning_rates[@]}"; do
  run_dir="$sweep_dir/lr${lr}"
  printf 'Training with lr=%s for %s epochs\n' "$lr" "$epochs"
  uv run trainClassifierGuidedClassifier.py --lr "$lr" --epochs "$epochs" --run-dir "$run_dir"
done

printf 'Reports and checkpoints saved in %s\n' "$sweep_dir"