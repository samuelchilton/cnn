import torch
import torch.nn as nn

from trainer import CHANNELS, GRID_SIZE, NUM_RES_BLOCKS


class ResBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(CHANNELS, CHANNELS, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(CHANNELS)
        self.conv2 = nn.Conv2d(CHANNELS, CHANNELS, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(CHANNELS)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        residual = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + residual)


class PolicyNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, CHANNELS, kernel_size=3, padding=1),
            nn.BatchNorm2d(CHANNELS),
            nn.ReLU(inplace=True),
        )
        self.tower = nn.Sequential(*[ResBlock() for _ in range(NUM_RES_BLOCKS)])
        self.policy_head = nn.Sequential(
            nn.Conv2d(CHANNELS, 2, kernel_size=1),
            nn.BatchNorm2d(2),
            nn.ReLU(inplace=True),
            nn.Flatten(),
            nn.Linear(2 * GRID_SIZE * GRID_SIZE, GRID_SIZE * GRID_SIZE),
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.tower(x)
        return self.policy_head(x)


def mask_logits(logits, occupied_mask):
    """
    Set logits for occupied cells to -inf.
    logits:        (batch, GRID_SIZE²) tensor
    occupied_mask: (GRID_SIZE²,) boolean tensor or numpy array — True where occupied
    """
    mask = torch.as_tensor(occupied_mask, dtype=torch.bool, device=logits.device)
    return logits.masked_fill(mask.unsqueeze(0), float('-inf'))
