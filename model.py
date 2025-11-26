

import torch
import torch.nn as nn
import torchvision.transforms.functional as TF


class DoubleConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, 1, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, 1, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class UNET(nn.Module):
    def __init__(
            self,
            in_channels: int = 3,
            out_channels: int = 1,
            features: list[int] | None = None,
            use_dropout: bool = False,
    ) -> None:
        super().__init__()

        if features is None:
            features = [64, 128, 256, 512]

        self.ups = nn.ModuleList()
        self.downs = nn.ModuleList()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        current_in = in_channels
        for feature in features:
            self.downs.append(DoubleConv(current_in, feature))
            current_in = feature

        bottleneck_layers = [DoubleConv(features[-1], features[-1] * 2)]
        if use_dropout:
            bottleneck_layers.append(nn.Dropout(p=0.5))
        self.bottleneck = nn.Sequential(*bottleneck_layers)

        for feature in reversed(features):
            self.ups.append(
                nn.ConvTranspose2d(
                    feature * 2, feature, kernel_size=2, stride=2
                )
            )
            self.ups.append(DoubleConv(feature * 2, feature))

        self.final_conv = nn.Conv2d(features[0], out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skip_connections: list[torch.Tensor] = []

        for down in self.downs:
            x = down(x)
            skip_connections.append(x)
            x = self.pool(x)

        x = self.bottleneck(x)
        skip_connections = skip_connections[::-1]

        for idx in range(0, len(self.ups), 2):
            x = self.ups[idx](x)
            skip_connection = skip_connections[idx // 2]

            if x.shape[2:] != skip_connection.shape[2:]:
                x = TF.resize(x, size=skip_connection.shape[2:])

            concat_skip = torch.cat((skip_connection, x), dim=1)
            x = self.ups[idx + 1](concat_skip)
        return self.final_conv(x)


def test() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    x = torch.randn((2, 3, 160, 240)).to(device)
    model = UNET(in_channels=3, out_channels=1).to(device)
    preds = model(x)
    assert preds.shape == (2, 1, 160, 240), f"Got shape {preds.shape}"
    print("UNET forward pass OK, output shape:", preds.shape)


if __name__ == "__main__":
    test()
