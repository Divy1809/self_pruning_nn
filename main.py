import torch
import torch.optim as optim
import torch.nn as nn
import matplotlib.pyplot as plt

from model import Net
from utils import get_data
from train import sparsity_loss

# ========== DEVICE ==========
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# ========== DATA ==========
trainloader, testloader = get_data()


# ========== HELPER FUNCTIONS ==========

def calculate_sparsity(model):
    """Calculate % of gates that are nearly zero (pruned)."""
    total = 0
    zero = 0

    for module in model.modules():
        if hasattr(module, 'gate_scores'):
            gates = torch.sigmoid(module.gate_scores)

            total += gates.numel()
            zero += (gates < 1e-2).sum().item()

    return 100 * zero / total


def test(model, testloader):
    """Calculate test accuracy."""
    correct = 0
    total = 0

    model.eval()

    with torch.no_grad():
        for images, labels in testloader:
            images, labels = images.to(device), labels.to(device)

            outputs = model(images)
            _, predicted = torch.max(outputs, 1)

            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    return 100 * correct / total


def plot_gates(model, lambda_val):
    """Plot histogram of gate values after training."""
    all_gates = []

    for module in model.modules():
        if hasattr(module, 'gate_scores'):
            gates = torch.sigmoid(module.gate_scores).detach().cpu().numpy()
            all_gates.extend(gates.flatten())

    plt.figure(figsize=(8, 5))
    plt.hist(all_gates, bins=50, color='steelblue', edgecolor='black')
    plt.title(f"Gate Distribution (lambda={lambda_val})")
    plt.xlabel("Gate Value")
    plt.ylabel("Frequency")
    plt.savefig(f"gate_distribution_lambda_{lambda_val}.png", dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  -> Gate plot saved: gate_distribution_lambda_{lambda_val}.png")


def train_experiment(lambda_val, epochs=5):
    """Train model with a given lambda and return accuracy + sparsity."""
    print(f"\n{'='*50}")
    print(f"  EXPERIMENT: lambda = {lambda_val}")
    print(f"{'='*50}")

    model = Net().to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(epochs):
        model.train()
        total_loss = 0

        for images, labels in trainloader:
            images, labels = images.to(device), labels.to(device)

            outputs = model(images)

            ce_loss = criterion(outputs, labels)
            sp_loss = sparsity_loss(model)

            loss = ce_loss + lambda_val * sp_loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        print(f"  Epoch {epoch+1}/{epochs}, Loss: {total_loss:.2f}")

    # After training — calculate metrics
    accuracy = test(model, testloader)
    sparsity = calculate_sparsity(model)

    print(f"  Accuracy: {accuracy:.2f}%")
    print(f"  Sparsity: {sparsity:.2f}%")

    # Plot gate distribution
    plot_gates(model, lambda_val)

    return accuracy, sparsity


# ========== STEP 10: RUN ALL 3 EXPERIMENTS ==========

if __name__ == "__main__":
    lambdas = [0.0001, 0.001, 0.01]
    results = []

    for lam in lambdas:
        acc, spar = train_experiment(lam)
        results.append((lam, acc, spar))

    # ========== PRINT RESULTS TABLE ==========
    print(f"\n{'='*50}")
    print("  FINAL RESULTS")
    print(f"{'='*50}")
    print(f"  {'Lambda':<12} {'Accuracy':<12} {'Sparsity':<12}")
    print(f"  {'-'*36}")

    for lam, acc, spar in results:
        print(f"  {lam:<12} {acc:<12.2f} {spar:<12.2f}")

    # ========== COMPARISON BAR CHART ==========
    fig, ax1 = plt.subplots(figsize=(8, 5))

    x = range(len(lambdas))
    accs = [r[1] for r in results]
    spars = [r[2] for r in results]

    bar_width = 0.35
    bars1 = ax1.bar([i - bar_width/2 for i in x], accs, bar_width,
                    label='Accuracy (%)', color='steelblue')
    bars2 = ax1.bar([i + bar_width/2 for i in x], spars, bar_width,
                    label='Sparsity (%)', color='coral')

    ax1.set_xlabel('Lambda')
    ax1.set_ylabel('Percentage (%)')
    ax1.set_title('Accuracy vs Sparsity for Different Lambda Values')
    ax1.set_xticks(list(x))
    ax1.set_xticklabels([str(l) for l in lambdas])
    ax1.legend()

    plt.savefig("results_comparison.png", dpi=150, bbox_inches='tight')
    plt.close()
    print("\n  -> Comparison chart saved: results_comparison.png")

    print("\n  [DONE] All experiments complete!")