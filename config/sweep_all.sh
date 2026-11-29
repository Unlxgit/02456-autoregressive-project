set -euo pipefail

bash sweep_mlp.sh
bash sweep_lstm.sh
bash sweep_classifier_guided.sh