def sparsity_loss(model):
    loss = 0
    total_elements = 0

    for module in model.modules():
        if hasattr(module, 'gate_scores'):
            gates = torch.sigmoid(module.gate_scores)
            loss += torch.sum(gates)
            total_elements += gates.numel()

    return loss / total_elements