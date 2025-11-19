import csv
import matplotlib.pyplot as plt

rounds = []
accuracies = []

with open("results/history.csv", "r") as f:
    reader = csv.reader(f)
    next(reader)  # Skip header
    for row in reader:
        if row:  # avoid empty lines
            rounds.append(int(row[0]))
            accuracies.append(float(row[1]))

plt.plot(rounds, accuracies, marker="o")
plt.title("Federated Learning Accuracy per Round")
plt.xlabel("Round")
plt.ylabel("Accuracy")
plt.grid(True)
plt.show()
