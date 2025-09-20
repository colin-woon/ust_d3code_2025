import torch
import torch.nn as nn
import torch.nn.functional as F
import pennylane as qml

# ----------------- Quantum Circuit Definition -----------------
# These values should ideally come from a config, but are hardcoded for now
# to match the training script.
N_QUBITS = 4

# Define the quantum device
dev = qml.device("default.qubit", wires=N_QUBITS)

@qml.qnode(dev, interface='torch', diff_method='backprop')
def quantum_circuit(inputs, weights):
    """The quantum circuit that will be used as a layer."""
    qml.AngleEmbedding(inputs, wires=range(N_QUBITS))
    qml.BasicEntanglerLayers(weights, wires=range(N_QUBITS))
    return qml.expval(qml.PauliZ(0))


# ----------------- Model Class Definitions -----------------

class ClassicalCNN(nn.Module):
    def __init__(self, input_size):
        super(ClassicalCNN, self).__init__()
        self.conv1 = nn.Conv1d(1, 32, kernel_size=3)
        self.pool1 = nn.MaxPool1d(2)
        self.conv2 = nn.Conv1d(32, 64, kernel_size=3)
        self.pool2 = nn.MaxPool1d(2)

        # Calculate the flattened size after convolution layers
        # This is a rough calculation, will be adjusted dynamically
        conv_output_size = self._get_conv_output_size(input_size)

        self.fc1 = nn.Linear(conv_output_size, 128)
        self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(128, 1)
        self.sigmoid = nn.Sigmoid()
        self.relu = nn.ReLU()

    def _get_conv_output_size(self, input_size):
        # Simulate forward pass to get the correct size
        x = torch.zeros(1, 1, input_size)
        x = self.pool1(F.relu(self.conv1(x)))
        x = self.pool2(F.relu(self.conv2(x)))
        return x.view(1, -1).size(1)

    def forward(self, x):
        x = self.pool1(self.relu(self.conv1(x)))
        x = self.pool2(self.relu(self.conv2(x)))
        x = x.view(x.size(0), -1)  # Flatten
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.sigmoid(self.fc2(x))
        return x


class HybridModel(nn.Module):
    """
    A hybrid classical-quantum model.
    """
    def __init__(self, classical_model_path, input_size, n_qubits, n_layers):
        super(HybridModel, self).__init__()

        # Load the pre-trained classical model
        classical_model = ClassicalCNN(input_size)
        classical_model.load_state_dict(torch.load(classical_model_path))

        # Create the feature extractor from the classical model (conv layers)
        self.feature_extractor = nn.Sequential(
            classical_model.conv1,
            classical_model.relu,
            classical_model.pool1,
            classical_model.conv2,
            classical_model.relu,
            classical_model.pool2
        )
        self.feature_extractor.eval() # Set to evaluation mode

        # Determine the output size of the feature extractor
        with torch.no_grad():
            dummy_input = torch.zeros(1, 1, input_size)
            flattened_size = self.feature_extractor(dummy_input).view(1, -1).size(1)

        # A classical layer to connect the feature extractor to the quantum layer
        self.pre_quantum_dense = nn.Linear(flattened_size, n_qubits)
        self.relu = nn.ReLU()

        # The quantum layer
        weight_shapes = {"weights": (n_layers, n_qubits)}
        self.quantum_layer = qml.qnn.TorchLayer(quantum_circuit, weight_shapes)

    def forward(self, x):
        # Pass through the classical feature extractor
        x = self.feature_extractor(x)
        x = x.view(x.size(0), -1)  # Flatten

        # Pass through the connecting dense layer
        x = self.pre_quantum_dense(x)
        x = self.relu(x)

        # Pass through the quantum layer
        # The output of TorchLayer is the expectation value, which is between -1 and 1.
        # We'll scale it to be between 0 and 1 to act like a probability.
        x = self.quantum_layer(x)
        x = (x + 1) / 2
        return x
