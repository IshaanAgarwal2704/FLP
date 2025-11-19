import flwr as fl
import csv
import os
from utils import build_model
from flwr.common import parameters_to_ndarrays
from flwr.server.strategy import FedAvg

ROUNDS = 5

HISTORY_PATH = "results/history.csv"
MODEL_DIR = "saved_models"


class SaveModelStrategy(FedAvg):

    def aggregate_evaluate(self, rnd, results, failures):
        

        accuracies = []
        for _, eval_res in results:
            if "accuracy" in eval_res.metrics:
                accuracies.append(eval_res.metrics["accuracy"])

        if len(accuracies) > 0:
            avg_acc = sum(accuracies) / len(accuracies)

            os.makedirs("results", exist_ok=True)
            with open(HISTORY_PATH, "a", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([rnd, avg_acc])

            print(f"[Server] Round {rnd} accuracy saved: {avg_acc:.4f}")
        else:
            print("[Server] WARNING: No accuracy metrics received.")

        # Continue with default aggregation
        return super().aggregate_evaluate(rnd, results, failures)

    def aggregate_fit(self, rnd, results, failures):
        aggregated_params, aggregated_metrics = super().aggregate_fit(
            rnd, results, failures
        )

        if aggregated_params is not None:
            weights = parameters_to_ndarrays(aggregated_params)
            model = build_model()
            model.set_weights(weights)

            os.makedirs(MODEL_DIR, exist_ok=True)
            model.save(f"{MODEL_DIR}/global_model_round_{rnd}.h5")

            print(f"[Server] Saved global model for round {rnd}")

        return aggregated_params, aggregated_metrics


if __name__ == "__main__":

    os.makedirs("results", exist_ok=True)
    with open(HISTORY_PATH, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["round", "accuracy"])

    strategy = SaveModelStrategy(
        min_fit_clients=3,
        min_available_clients=3,
        min_evaluate_clients=3
    )

    fl.server.start_server(
        server_address="127.0.0.1:8080",
        config=fl.server.ServerConfig(num_rounds=ROUNDS),
        strategy=strategy,
    )
