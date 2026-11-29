set -euo pipefail

dims=(32 64 128 256 512)
layer_counts=(1 2 3 4)
learning_rates=(0.01 0.001 0.0003)

sweep_dir="runs/classifier_free_sweep_$(date +%Y%m%d_%H%M%S)"

for dim in "${dims[@]}"; do
  for layers in "${layer_counts[@]}"; do
    for lr in "${learning_rates[@]}"; do
      run_dir="$sweep_dir/dim${dim}_layers${layers}_lr${lr}"
      echo "Running dim=$dim layers=$layers lr=$lr"

      uv run trainClassifierFreeGuided.py \
        --dim "$dim" \
        --layers "$layers" \
        --lr "$lr" \
        --run-dir "$run_dir"
    done
  done
done

echo "Reports and checkpoints saved in $sweep_dir"