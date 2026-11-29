set -euo pipefail

dims=(32 64 128 256)
learning_rates=(0.01 0.001 0.0003)
embed=(40)
epoch_counts=(20)

sweep_dir="runs/mlp_sweep_$(date +%Y%m%d_%H%M%S)"

for dim in "${dims[@]}"; do
  for lr in "${learning_rates[@]}"; do
    for epochs in "${epoch_counts[@]}"; do
      run_dir="$sweep_dir/dim${dim}_lr${lr}_epochs${epochs}"
      uv run trainMLP.py --dim "$dim" --lr "$lr" --embed "$embed" --epochs "$epochs" --run-dir "$run_dir"
    done
  done
done

echo "Reports and checkpoints saved in $sweep_dir"