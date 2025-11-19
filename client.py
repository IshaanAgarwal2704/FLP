import flwr as fl
import argparse
from utils import build_model, get_mnist_data, partition_data_iid

# -----------------------------------------
# Parse client ID (CID)
# -----------------------------------------
parser = argparse.ArgumentParser()
parser.add_argument("--cid", type=int, default=0)
parser.add_argument("--num_clients", type=int, default=3)
args = parser.parse_args()

CID = args.cid
NUM_CLIENTS = args.num_clients

# -----------------------------------------
# Load and partition MNIST data
# -----------------------------------------
(x_train, y_train), (x_test, y_test) = get_mnist_data()
client_partitions = partition_data_iid(x_train, y_train, num_clients=NUM_CLIENTS)

x_local, y_local = client_partitions[CID]

# -----------------------------------------
# Build model
# -----------------------------------------
model = build_model()

# -----------------------------------------
# Client
# -----------------------------------------
class MnistClient(fl.client.NumPyClient):

    def get_parameters(self, config):
        return model.get_weights()

    def fit(self, parameters, config):
        model.set_weights(parameters)

        model.fit(
            x_local, y_local,
            epochs=1,
            batch_size=32,
            verbose=0
        )

        # *** FIXED RETURN ***
        return model.get_weights(), len(x_local), {"fit":1}

    def evaluate(self, parameters, config):
        model.set_weights(parameters)
        loss, acc = model.evaluate(x_test, y_test, verbose=0)
        
        print(f"[CLIENT {CID}] evaluate accuracy = {acc}")

        return float(loss), len(x_test), {"accuracy": float(acc)}

# -----------------------------------------
# Start client
# -----------------------------------------
if __name__ == "__main__":
    fl.client.start_client(
        server_address="127.0.0.1:8080",
        client=MnistClient().to_client()
    )
