import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.utils.data import Dataset, DataLoader


class GRU_TAE(nn.Module):
    """
    GRU-TAE: Gated Recurrent Unit — Trajectory Autoencoder
    Paper: "Real-time trajectory prediction of a ping-pong ball using a GRU-TAE"

    Encoder:  Reshape → GRU(16) → GRU(16)  → latent vector (16-dim)
    Decoder:  Dense(64) → Dense(output_dim) → Reshape
    """

    def __init__(self, time_steps=200, input_channels=4, output_channels=3,
                 gru_units_1=16, latent_dim=16, decoder_hidden=64):
        super().__init__()

        self.time_steps = time_steps
        self.input_channels = input_channels
        self.output_channels = output_channels
        self.gru_units_1 = gru_units_1
        self.latent_dim = latent_dim
        self.decoder_hidden = decoder_hidden

        output_dim = time_steps * output_channels

        # --- Encoder ---
        self.gru1 = nn.GRU(
            input_size=input_channels,
            hidden_size=gru_units_1,
            batch_first=True,
        )
        self.gru2 = nn.GRU(
            input_size=gru_units_1,
            hidden_size=latent_dim,
            batch_first=True,
        )

        # --- Decoder ---
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, decoder_hidden),
            nn.ELU(),
            nn.Linear(decoder_hidden, output_dim),
        )

    def forward(self, x):
        """
        x: (batch, time_steps, channels, 1)
        returns: (batch, time_steps, output_channels, 1)
        """
        # Squeeze trailing dim: (B, T, C, 1) → (B, T, C)
        x = x.squeeze(-1)

        # Encoder
        out, _ = self.gru1(x)              # (B, T, 16)
        out = F.elu(out)
        _, h_n = self.gru2(out)           # h_n: (1, B, latent_dim)
        latent = h_n.squeeze(0)           # (B, latent_dim)

        # Decoder
        decoded = self.decoder(latent)     # (B, T * 3)
        decoded = decoded.view(-1, self.time_steps, self.output_channels, 1)

        return decoded

    def encode(self, x):
        x = x.squeeze(-1)
        out, _ = self.gru1(x)
        out = F.elu(out)
        _, h_n = self.gru2(out)
        return h_n.squeeze(0)

    def decode(self, latent):
        decoded = self.decoder(latent)
        return decoded.view(-1, self.time_steps, self.output_channels, 1)


# ---------------------------------------------------------------------------
#  Data utilities — ported from the original TF codebase
# ---------------------------------------------------------------------------

def create_sparse_data(x_train, nb_data, time_range=(20, 200)):
    """
    For each sample: pick a random cutoff, zero out positions after it,
    and append a binary mask channel.

    x_train: (N, T, 3, 1)  — full trajectories
    Returns: x_sparse, y_sparse  — both (nb_data, T, 4, 1)
    """
    N = x_train.shape[0]
    T = x_train.shape[1]
    indices = np.random.randint(0, N, size=nb_data)

    x_sparse = np.zeros((nb_data, T, 4, 1), dtype=np.float32)
    y_sparse = np.zeros((nb_data, T, 3, 1), dtype=np.float32)

    for i, idx in enumerate(indices):
        t_cut = np.random.randint(*time_range)
        traj = x_train[idx].copy()  # (T, 3, 1)
        y_sparse[i] = traj

        # Zero out unseen positions
        traj[t_cut:] = 0.0

        # Build mask: 1 = observed, 0 = unseen
        mask = np.ones((T, 1, 1), dtype=np.float32)
        mask[t_cut:] = 0.0

        x_sparse[i] = np.concatenate([traj, mask], axis=1)

    return torch.from_numpy(x_sparse), torch.from_numpy(y_sparse)


def make_sparse_batch(x_batch, nb_obs):
    """
    Convert a batch of full trajectories into sparse (masked) inputs
    with a fixed observation length.

    x_batch: (B, T, 3, 1)
    Returns: (B, T, 4, 1)
    """
    T = x_batch.shape[1]
    x_sparse = x_batch.clone()
    x_sparse[:, nb_obs:] = 0.0

    mask = torch.ones(x_batch.shape[0], T, 1, 1)
    mask[:, nb_obs:] = 0.0

    return torch.cat([x_sparse, mask], dim=1)


class TrajectoryDataset(Dataset):
    def __init__(self, X):
        self.X = torch.from_numpy(X.astype(np.float32))

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx]


# ---------------------------------------------------------------------------
#  The model interface — same API as the original TAE / GRU_TAE classes
# ---------------------------------------------------------------------------

class GRU_TAEModel:
    """Thin wrapper to mirror the original TF API."""

    def __init__(self, input_shape, output_shape, latent_space_dim=16):
        self.input_shape = input_shape    # (T, C_in, 1)
        self.output_shape = output_shape  # (T, C_out, 1)
        self.latent_space_dim = latent_space_dim

        self.T = input_shape[0]
        self.C_in = input_shape[1]
        self.C_out = output_shape[1]

        self.model = GRU_TAE(
            time_steps=self.T,
            input_channels=self.C_in,
            output_channels=self.C_out,
            latent_dim=latent_space_dim,
        )
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)

        self.optimizer = None
        self.loss_fn = nn.MSELoss()

    def summary(self):
        print(self.model)

    def compile(self, learning_rate=0.001):
        self.optimizer = torch.optim.Adam(
            self.model.parameters(), lr=learning_rate
        )

    def train(self, x_sparse, x_train, batch_size, num_epochs):
        x_sparse = x_sparse.to(self.device) if isinstance(x_sparse, torch.Tensor) \
                   else torch.from_numpy(x_sparse.astype(np.float32)).to(self.device)
        x_train = x_train.to(self.device) if isinstance(x_train, torch.Tensor) \
                  else torch.from_numpy(x_train.astype(np.float32)).to(self.device)

        n = len(x_sparse)
        val_size = max(1, int(n * 0.1))
        indices = np.random.permutation(n)
        train_idx, val_idx = indices[val_size:], indices[:val_size]

        for epoch in range(num_epochs):
            np.random.shuffle(train_idx)
            epoch_loss = 0.0
            n_batches = 0

            for start in range(0, len(train_idx), batch_size):
                batch_idx = train_idx[start:start + batch_size]
                xb = x_sparse[batch_idx]
                yb = x_train[batch_idx]

                self.optimizer.zero_grad()
                pred = self.model(xb)
                loss = self.loss_fn(pred, yb)
                loss.backward()
                self.optimizer.step()

                epoch_loss += loss.item()
                n_batches += 1

            # Validation
            with torch.no_grad():
                val_pred = self.model(x_sparse[val_idx])
                val_loss = self.loss_fn(val_pred, x_train[val_idx]).item()

            if (epoch + 1) % 20 == 0 or epoch == 0:
                print(f"Epoch {epoch+1:3d}/{num_epochs}  "
                      f"train_loss: {epoch_loss/n_batches:.6f}  "
                      f"val_loss: {val_loss:.6f}")

    def predict(self, data):
        self.model.eval()
        if not isinstance(data, torch.Tensor):
            data = torch.from_numpy(data.astype(np.float32))
        data = data.to(self.device)
        with torch.no_grad():
            latent = self.model.encode(data)
            reconstructed = self.model.decode(latent)
        return reconstructed.cpu().numpy(), latent.cpu().numpy()


# ---------------------------------------------------------------------------
#  Usage example — equivalent to main_simulation.py
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import pickle

    # --- Config ---
    LEARNING_RATE = 0.01
    BATCH_SIZE = 512
    EPOCHS = 200
    NB_DATA = 10000
    LENGTH_PRED = 130
    NB_TRAJ_TRAIN = 1800
    VAL_SIZE = 0.1

    # --- Load data ---
    with open("simulated_dataset.pkl", "rb") as f:
        saved_data = pickle.load(f)

    X = saved_data[:, :, 0:3]                    # (N, T, 3)
    X = X.reshape(X.shape + (1,))                # (N, T, 3, 1)

    # Train / test split
    n_train = int(round(len(X) * (1 - VAL_SIZE)))
    x_train = X[:NB_TRAJ_TRAIN]
    x_test = X[n_train:]

    # Add noise
    noise = np.random.normal(0, 0.002, size=x_train.shape).astype(np.float32)
    noise = np.clip(noise, -0.01, 0.01)
    x_train = x_train + noise

    # Create sparse training data
    x_sparse, y_sparse = create_sparse_data(x_train, NB_DATA)
    x_sparse = x_sparse[:, :LENGTH_PRED]
    y_sparse = y_sparse[:, :LENGTH_PRED]

    # --- Build & train ---
    T = LENGTH_PRED
    model = GRU_TAEModel(
        input_shape=(T, 4, 1),
        output_shape=(T, 3, 1),
        latent_space_dim=16,
    )
    model.summary()
    model.compile(learning_rate=LEARNING_RATE)
    model.train(x_sparse, y_sparse, batch_size=BATCH_SIZE, num_epochs=EPOCHS)

    # --- Test ---
    x_test_batch = torch.from_numpy(x_test[:10, :T]).float()
    test_sparse = make_sparse_batch(x_test_batch, nb_obs=60)
    recon, latent = model.predict(test_sparse.numpy())

    print(f"\nReconstruction shape: {recon.shape}")   # (10, T, 3, 1)
    print(f"Latent shape:        {latent.shape}")      # (10, 16)
