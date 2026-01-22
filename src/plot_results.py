import json
import matplotlib.pyplot as plt

# Load metrics
with open("results/centralized_metrics.json") as f:
    centralized = json.load(f)

with open("results/federated_metrics.json") as f:
    federated = json.load(f)

centralized_acc = [x[2] for x in centralized]
federated_acc = federated

plt.figure()
plt.plot(range(1, len(centralized_acc)+1), centralized_acc, label="Centralized")
plt.plot(range(1, len(federated_acc)+1), federated_acc, label="Federated (FedAvg)")
plt.xlabel("Epochs / Rounds")
plt.ylabel("Accuracy")
plt.title("Centralized vs Federated Learning")
plt.legend()
plt.grid(True)
plt.savefig("results/plots/accuracy_comparison.png")
plt.show()
