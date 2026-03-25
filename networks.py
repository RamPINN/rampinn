__all__ = ["RamPINN"]

import pdb

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualBlock1D(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=None):
        super(ResidualBlock1D, self).__init__()
        if padding is None:
            padding = kernel_size // 2  # maintain same length
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size, stride=1, padding=padding)
        self.bn2 = nn.BatchNorm1d(out_channels)
        # Downsample if dimensions differ
        if in_channels != out_channels or stride != 1:
            self.downsample = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=stride),
                nn.BatchNorm1d(out_channels),
            )
        else:
            self.downsample = None

    def forward(self, x):
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        out += identity
        out = self.relu(out)
        return out


class DualOutputResNet1D(nn.Module):
    def __init__(self, input_length, num_channels=64, num_blocks=4):
        """
        input_length: number of spectral points (e.g., 2000)
        num_channels: number of channels used in convolution layers
        num_blocks: number of residual blocks
        """
        super(DualOutputResNet1D, self).__init__()
        # Initial convolution: from 1 channel to num_channels
        self.initial_conv = nn.Sequential(
            nn.Conv1d(1, num_channels, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm1d(num_channels),
            nn.ReLU(inplace=True),
        )
        # MaxPool to further reduce length
        self.maxpool = nn.MaxPool1d(kernel_size=3, stride=2, padding=1)

        # Build several residual blocks
        blocks = []
        for _ in range(num_blocks):
            blocks.append(ResidualBlock1D(num_channels, num_channels, kernel_size=3))
        self.res_blocks = nn.Sequential(*blocks)

        # Two output heads for resonant and NRB estimates.
        # Each head maps from num_channels to 1 channel using a 1x1 conv.
        self.fc_res = nn.Conv1d(num_channels, 1, kernel_size=1)
        self.fc_nrb = nn.Conv1d(num_channels, 1, kernel_size=1)

        # Upsample layer to restore original resolution.
        # With stride 2 then maxpool (stride 2), the output length becomes ~input_length/4.
        # We upsample by a factor of 4.
        self.upsample = nn.Upsample(scale_factor=4, mode="linear", align_corners=True)
        self.alpha = nn.Parameter(torch.tensor(1.0))
        self.beta = nn.Parameter(torch.tensor(0.0))

    def forward(self, x) -> tuple[torch.Tensor, torch.Tensor]:
        """
        x: Tensor of shape (batch, s)
        Returns:
          y_pred: predicted Raman spectrum (resonant component), shape (batch, s)
          y_res: resonant branch output, shape (batch, s)
          y_nrb: NRB estimate, shape (batch, s)
        """
        # Unsqueeze to add channel dimension: (batch, 1, s)
        if x.dim() == 2:
            x = x.unsqueeze(1)
        out = self.initial_conv(x)  # shape: (batch, num_channels, s/2)
        out = self.maxpool(out)  # shape: (batch, num_channels, s/4) approximately
        out = self.res_blocks(out)  # shape: (batch, num_channels, s/4)

        # Generate branch outputs
        y_res = self.fc_res(out)  # shape: (batch, 1, s/4)
        y_nrb = self.fc_nrb(out)  # shape: (batch, 1, s/4)

        # Upsample back to original spectral length
        y_res = self.upsample(y_res)  # shape: (batch, 1, s)
        y_nrb = self.upsample(y_nrb)  # shape: (batch, 1, s)

        # Squeeze the channel dimension: (batch, s)
        y_res = y_res.squeeze(1)
        y_nrb = y_nrb.squeeze(1)

        # The final predicted Raman is taken as the resonant component.
        # y_pred = y_res
        return y_res, y_nrb


class CAE_7(nn.Module):
    def __init__(self, data_len, kernel_size=7, is_skip=False):
        super(CAE_7, self).__init__()
        kernel_size = kernel_size
        print("Kernel size: {}".format(kernel_size))
        self.encoder1 = encoder(
            data_len=data_len,
            inplanes=1,
            planes=64,
            kernel_size=kernel_size,
            stride=1,
            padding=0,
        )
        self.en1_num_feature = self.encoder1.feature_len
        self.encoder2 = encoder(
            data_len=self.en1_num_feature,
            inplanes=64,
            planes=128,
            kernel_size=kernel_size,
            stride=2,
            padding=0,
        )
        self.en2_num_feature = self.encoder2.feature_len
        self.encoder3 = encoder(
            data_len=self.en2_num_feature,
            inplanes=128,
            planes=256,
            kernel_size=kernel_size,
            stride=2,
            padding=0,
        )
        self.en3_num_feature = self.encoder3.feature_len
        self.encoder4 = encoder(
            data_len=self.en3_num_feature,
            inplanes=256,
            planes=512,
            kernel_size=kernel_size,
            stride=2,
            padding=0,
        )
        self.en4_num_feature = self.encoder4.feature_len
        self.encoder5 = encoder(
            data_len=self.en4_num_feature,
            inplanes=512,
            planes=1024,
            kernel_size=kernel_size,
            stride=2,
            padding=0,
        )
        self.en5_num_feature = self.encoder5.feature_len
        self.encoder6 = encoder(
            data_len=self.en5_num_feature,
            inplanes=1024,
            planes=2048,
            kernel_size=kernel_size,
            stride=2,
            padding=0,
        )
        self.en6_num_feature = self.encoder6.feature_len
        self.encoder7 = encoder(
            data_len=self.en6_num_feature,
            inplanes=2048,
            planes=2048,
            kernel_size=kernel_size,
            stride=1,
            padding=0,
        )
        self.en7_num_feature = self.encoder7.feature_len

        print("Latent space dimension {}".format(self.en7_num_feature))

        self.decoder1 = decoder(
            data_len=self.en7_num_feature,
            data_len_match=self.en6_num_feature,
            inplanes=2048,
            planes=2048,
            kernel_size=kernel_size,
            stride=1,
            padding=0,
        )
        self.decoder2 = decoder(
            data_len=self.en6_num_feature,
            data_len_match=self.en5_num_feature,
            inplanes=2048,
            planes=1024,
            kernel_size=kernel_size,
            stride=2,
            padding=0,
        )
        self.decoder3 = decoder(
            data_len=self.en5_num_feature,
            data_len_match=self.en4_num_feature,
            inplanes=1024,
            planes=512,
            kernel_size=kernel_size,
            stride=2,
            padding=0,
        )
        self.decoder4 = decoder(
            data_len=self.en4_num_feature,
            data_len_match=self.en3_num_feature,
            inplanes=512,
            planes=256,
            kernel_size=kernel_size,
            stride=2,
            padding=0,
        )
        self.decoder5 = decoder(
            data_len=self.en3_num_feature,
            data_len_match=self.en2_num_feature,
            inplanes=256,
            planes=128,
            kernel_size=kernel_size,
            stride=2,
            padding=0,
        )
        self.decoder6 = decoder(
            data_len=self.en2_num_feature,
            data_len_match=self.en1_num_feature,
            inplanes=128,
            planes=64,
            kernel_size=kernel_size,
            stride=2,
            padding=0,
        )

        kernel_size = kernel_size
        stride = 1
        output_padding = 0
        padding = 0
        dilation = 1

        last_feature_len = cal_dconv_feature(self.en1_num_feature, kernel_size, stride, padding, dilation, output_padding)
        if data_len > last_feature_len:
            padding = data_len - last_feature_len
            pdb.set_trace()
        else:
            padding = 0
        self.feature_len = cal_dconv_feature(self.en1_num_feature, kernel_size, stride, padding, dilation, output_padding)
        self.decoder7_out1 = nn.ConvTranspose1d(
            64,
            1,
            kernel_size=kernel_size,
            stride=stride,
            bias=False,
            padding=padding,
            dilation=dilation,
            output_padding=output_padding,
        )
        self.decoder7_out2 = nn.ConvTranspose1d(
            64,
            1,
            kernel_size=kernel_size,
            stride=stride,
            bias=False,
            padding=padding,
            dilation=dilation,
            output_padding=output_padding,
        )

        self.sigmoid = nn.Sigmoid()
        self.is_skip = is_skip

    def forward(self, x):
        x = x.unsqueeze(1)
        en1 = self.encoder1(x)
        en2 = self.encoder2(en1)
        en3 = self.encoder3(en2)
        en4 = self.encoder4(en3)
        en5 = self.encoder5(en4)
        en6 = self.encoder6(en5)
        encoding = self.encoder7(en6)

        de1 = self.decoder1(encoding)
        if self.is_skip:
            de2 = self.decoder2(de1 + en6)
            de3 = self.decoder3(de2 + en5)
            de4 = self.decoder4(de3 + en4)
            de5 = self.decoder5(de4 + en3)
            de6 = self.decoder6(de5 + en2)
        else:
            de2 = self.decoder2(de1)
            de3 = self.decoder3(de2)
            de4 = self.decoder4(de3)
            de5 = self.decoder5(de4)
            de6 = self.decoder6(de5)
        out1 = self.sigmoid(self.decoder7_out1(de6))
        out2 = self.sigmoid(self.decoder7_out2(de6))
        return out1.squeeze(1), out2.squeeze(1)


def cal_conv_feature(L_in, kernel_size, stride, padding):
    return (L_in - kernel_size + 2 * padding) // stride + 1


def cal_dconv_feature(L_in, kernel_size, stride, padding, dilation, output_padding):
    return (L_in - 1) * stride - 2 * padding + dilation * (kernel_size - 1) + output_padding + 1


# construct autoencoder
class encoder(nn.Module):
    def __init__(self, data_len, inplanes, planes, kernel_size, stride=1, padding=0):
        super(encoder, self).__init__()
        self.feature_len = cal_conv_feature(data_len, kernel_size, stride, padding)
        self.conv1 = nn.Conv1d(
            inplanes,
            planes,
            kernel_size=kernel_size,
            stride=stride,
            bias=False,
            padding=padding,
        )
        self.bn1 = nn.BatchNorm1d(num_features=planes)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        return x


# construct autoencoder
class decoder(nn.Module):
    def __init__(
        self,
        data_len,
        data_len_match,
        inplanes,
        planes,
        kernel_size,
        stride=1,
        padding=0,
        dilation=1,
        output_padding=0,
    ):
        super(decoder, self).__init__()
        self.feature_len = cal_dconv_feature(data_len, kernel_size, stride, padding, dilation, output_padding)
        if data_len_match > self.feature_len:
            output_padding = data_len_match - self.feature_len
        else:
            output_padding = 0
        self.feature_len = cal_dconv_feature(data_len, kernel_size, stride, padding, dilation, output_padding)

        self.conv1 = nn.ConvTranspose1d(
            inplanes,
            planes,
            kernel_size=kernel_size,
            stride=stride,
            bias=False,
            padding=padding,
            dilation=dilation,
            output_padding=output_padding,
        )
        self.bn1 = nn.BatchNorm1d(num_features=planes)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        return x


class ConvBlock1D(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=5, stride=1, padding=2, dilation=1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv1d(
                in_channels,
                out_channels,
                kernel_size,
                stride,
                padding,
                dilation,
                bias=False,
            ),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class UpBlock1D(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=5, stride=1, padding=2):
        super().__init__()
        self.up = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="linear", align_corners=False),
            nn.Conv1d(in_channels, out_channels, kernel_size, stride, padding, bias=False),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.up(x)


class SelfAttention1D(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.scale = dim**-0.5

    def forward(self, x: torch.Tensor):  # (B, C, T)
        B, C, T = x.shape
        x = x.permute(0, 2, 1)  # (B, T, C)
        Q = self.q(x)
        K = self.k(x)
        V = self.v(x)
        attn = torch.softmax(Q @ K.transpose(-2, -1) * self.scale, dim=-1)
        out = attn @ V
        return out.permute(0, 2, 1)  # (B, C, T)


class RamPINN(nn.Module):
    """
    RamPINN: A Physics-Informed Neural Network for spectral analysis using a U-Net architecture.
    This model processes 1D input signals (e.g., spectra) through an encoder-decoder structure
    with two parallel decoder branches: one for residual (res) and one for non-residual background (nrb).
    It incorporates convolutional blocks, average pooling, self-attention in the bottleneck, and
    upsampling with skip connections. Outputs are sigmoid-activated and interpolated to match
    the original input length or a custom dimension.


    Methods:
        __init__(input_len: int):
            Initializes the RamPINN model with the given input length.
            Args:
                input_len (int): The length of the input signal (used for output interpolation).

        forward(x: torch.Tensor, custom_output_dim: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
            Performs forward pass through the network.
            Args:
                x (torch.Tensor): Input tensor of shape (B, T), where B is batch size and T is time steps.
                custom_output_dim (bool, optional): If True, interpolates output to input length;
                    otherwise, uses original input length. Defaults to False.
            Returns:
                tuple[torch.Tensor, torch.Tensor]: Two tensors (out_res, out_nrb), each of shape (B, temp_len),
                    where temp_len is the interpolated length. out_res is the residual output,
                    out_nrb is the non-residual background output.
    """

    def __init__(self, input_len: int):
        super().__init__()

        self.orig_len = input_len

        self.enc1 = ConvBlock1D(1, 64)
        self.enc2 = ConvBlock1D(64, 128)
        self.enc3 = ConvBlock1D(128, 256)
        self.enc4 = ConvBlock1D(256, 512)

        self.pool = nn.AvgPool1d(2)

        self.bottleneck = nn.Sequential(ConvBlock1D(512, 512), SelfAttention1D(512), ConvBlock1D(512, 512))

        # Decoder branches
        self.up_res1 = UpBlock1D(512 + 512, 256)
        self.up_res2 = UpBlock1D(256 + 256, 128)
        self.up_res3 = UpBlock1D(128 + 128, 64)
        self.up_res4 = UpBlock1D(64 + 64, 32)
        self.out_res = nn.Conv1d(32, 1, kernel_size=1)

        self.up_nrb1 = UpBlock1D(512 + 512, 256)
        self.up_nrb2 = UpBlock1D(256 + 256, 128)
        self.up_nrb3 = UpBlock1D(128 + 128, 64)
        self.up_nrb4 = UpBlock1D(64 + 64, 32)
        self.out_nrb = nn.Conv1d(32, 1, kernel_size=1)

        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor, custom_output_dim: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Performs the forward pass of the network, processing input tensor through encoder-decoder architecture with two branches.
        Args:
            x (torch.Tensor): Input tensor of shape (B, T), where B is batch size and T is time/sequence length.
            custom_output_dim (bool, optional): If True, interpolates output to match input length x.shape[-1];
                otherwise, uses self.orig_len. Defaults to False.
        Returns:
            tuple[torch.Tensor, torch.Tensor]: A tuple containing two output tensors (out_res, out_nrb), each of shape (B, temp_len),
                where temp_len is the adjusted output length. out_res is from the residual branch, out_nrb from the NRB branch.
        """

        x = x.unsqueeze(1)  # (B, 1, T)

        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))

        b = self.bottleneck(self.pool(e4))

        # Decoder Res Branch
        d1r = self.up_res1(torch.cat([F.interpolate(b, size=e4.shape[-1], mode="linear"), e4], dim=1))
        d2r = self.up_res2(torch.cat([F.interpolate(d1r, size=e3.shape[-1], mode="linear"), e3], dim=1))
        d3r = self.up_res3(torch.cat([F.interpolate(d2r, size=e2.shape[-1], mode="linear"), e2], dim=1))
        d4r = self.up_res4(torch.cat([F.interpolate(d3r, size=e1.shape[-1], mode="linear"), e1], dim=1))
        out_res = self.sigmoid(self.out_res(d4r)).squeeze(1)

        # Decoder NRB Branch
        d1n = self.up_nrb1(torch.cat([F.interpolate(b, size=e4.shape[-1], mode="linear"), e4], dim=1))
        d2n = self.up_nrb2(torch.cat([F.interpolate(d1n, size=e3.shape[-1], mode="linear"), e3], dim=1))
        d3n = self.up_nrb3(torch.cat([F.interpolate(d2n, size=e2.shape[-1], mode="linear"), e2], dim=1))
        d4n = self.up_nrb4(torch.cat([F.interpolate(d3n, size=e1.shape[-1], mode="linear"), e1], dim=1))
        out_nrb = self.sigmoid(self.out_nrb(d4n)).squeeze(1)

        # Adjust output length if needed (useful for real-life specimen spectra)
        temp_len = self.orig_len if not custom_output_dim else x.shape[-1]
        out_res = F.interpolate(out_res.unsqueeze(1), size=temp_len, mode="linear", align_corners=False).squeeze(1)
        out_nrb = F.interpolate(out_nrb.unsqueeze(1), size=temp_len, mode="linear", align_corners=False).squeeze(1)

        return out_res, out_nrb


class DualOutputUNet(nn.Module):
    def __init__(self, input_len):
        super().__init__()

        self.enc1 = ConvBlock1D(1, 64)
        self.enc2 = ConvBlock1D(64, 128)
        self.enc3 = ConvBlock1D(128, 256)
        self.enc4 = ConvBlock1D(256, 512)

        self.pool = nn.AvgPool1d(2)

        self.bottleneck = nn.Sequential(ConvBlock1D(512, 512))

        # Decoder branches
        self.up_res1 = UpBlock1D(512 + 512, 256)
        self.up_res2 = UpBlock1D(256 + 256, 128)
        self.up_res3 = UpBlock1D(128 + 128, 64)
        self.up_res4 = UpBlock1D(64 + 64, 32)
        self.out_res = nn.Conv1d(32, 1, kernel_size=1)

        self.up_nrb1 = UpBlock1D(512 + 512, 256)
        self.up_nrb2 = UpBlock1D(256 + 256, 128)
        self.up_nrb3 = UpBlock1D(128 + 128, 64)
        self.up_nrb4 = UpBlock1D(64 + 64, 32)
        self.out_nrb = nn.Conv1d(32, 1, kernel_size=1)

        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = x.unsqueeze(1)  # (B, 1, T)

        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))

        b = self.bottleneck(self.pool(e4))

        # Decoder Res Branch
        d1r = self.up_res1(torch.cat([F.interpolate(b, size=e4.shape[-1], mode="linear"), e4], dim=1))
        d2r = self.up_res2(torch.cat([F.interpolate(d1r, size=e3.shape[-1], mode="linear"), e3], dim=1))
        d3r = self.up_res3(torch.cat([F.interpolate(d2r, size=e2.shape[-1], mode="linear"), e2], dim=1))
        d4r = self.up_res4(torch.cat([F.interpolate(d3r, size=e1.shape[-1], mode="linear"), e1], dim=1))
        out_res = self.sigmoid(self.out_res(d4r)).squeeze(1)

        # Decoder NRB Branch
        d1n = self.up_nrb1(torch.cat([F.interpolate(b, size=e4.shape[-1], mode="linear"), e4], dim=1))
        d2n = self.up_nrb2(torch.cat([F.interpolate(d1n, size=e3.shape[-1], mode="linear"), e3], dim=1))
        d3n = self.up_nrb3(torch.cat([F.interpolate(d2n, size=e2.shape[-1], mode="linear"), e2], dim=1))
        d4n = self.up_nrb4(torch.cat([F.interpolate(d3n, size=e1.shape[-1], mode="linear"), e1], dim=1))
        out_nrb = self.sigmoid(self.out_nrb(d4n)).squeeze(1)
        orig_len = x.shape[-1]  # Save the original input length
        # out_res = self.sigmoid(self.out_res(d4r)).squeeze(1)
        out_res = F.interpolate(out_res.unsqueeze(1), size=orig_len, mode="linear", align_corners=False).squeeze(1)

        # out_nrb = self.sigmoid(self.out_nrb(d4n)).squeeze(1)
        out_nrb = F.interpolate(out_nrb.unsqueeze(1), size=orig_len, mode="linear", align_corners=False).squeeze(1)

        return out_res, out_nrb

        # print(out_nrb.shape)
        # print(out_res.shape)

        # return out_res, out_nrb


# # Complex multiplication
# def compl_mul1d(a, b):
#     # (batch, in_channel, x ), (in_channel, out_channel, x) -> (batch, out_channel, x)
#     op = partial(torch.einsum, "bix,iox->box")
#     return torch.stack(
#         [
#             op(a[..., 0], b[..., 0]) - op(a[..., 1], b[..., 1]),
#             op(a[..., 1], b[..., 0]) + op(a[..., 0], b[..., 1]),
#         ],
#         dim=-1,
#    )


################################################################
#  1d fourier layer
################################################################
# class SpectralConv1d(nn.Module):
#     def __init__(self, in_channels, out_channels, modes1):
#         super(SpectralConv1d, self).__init__()
#         self.in_channels = in_channels
#         self.out_channels = out_channels
#         self.modes1 = modes1  # Number of Fourier modes to multiply, at most floor(N/2) + 1

#         self.scale = 1 / (in_channels * out_channels)
#         self.weights1 = nn.Parameter(self.scale * torch.rand(in_channels, out_channels, self.modes1, 2))

#     def forward(self, x):
#         batchsize = x.shape[0]
#         # Compute Fourier coeffcients up to factor of e^(- something constant)
#         x_ft = torch.fft.rfft(x)

#         # Multiply relevant Fourier modes
#         out_ft = torch.zeros(batchsize, self.in_channels, x.size(-1) // 2 + 1, 2, device=x.device)
#         out_ft[:, :, : self.modes1] = compl_mul1d(x_ft[:, :, : self.modes1], self.weights1)

#         # Return to physical space
#         x = torch.fft.irfft(out_ft, n=(x.size(-1)))
#         return x


# class SimpleBlock1d(nn.Module):
#     def __init__(self, modes, width):
#         super(SimpleBlock1d, self).__init__()

#         self.modes1 = modes
#         self.width = width
#         self.fc0 = nn.Linear(1, self.width)

#         self.conv0 = SpectralConv1d(self.width, self.width, self.modes1)
#         self.conv1 = SpectralConv1d(self.width, self.width, self.modes1)
#         self.conv2 = SpectralConv1d(self.width, self.width, self.modes1)
#         self.conv3 = SpectralConv1d(self.width, self.width, self.modes1)
#         self.w0 = nn.Conv1d(self.width, self.width, 1)
#         self.w1 = nn.Conv1d(self.width, self.width, 1)
#         self.w2 = nn.Conv1d(self.width, self.width, 1)
#         self.w3 = nn.Conv1d(self.width, self.width, 1)
#         self.bn0 = torch.nn.BatchNorm1d(self.width)
#         self.bn1 = torch.nn.BatchNorm1d(self.width)
#         self.bn2 = torch.nn.BatchNorm1d(self.width)
#         self.bn3 = torch.nn.BatchNorm1d(self.width)

#         self.fc1 = nn.Linear(self.width, 128)
#         self.fc2 = nn.Linear(128, 1)

#     def forward(self, x):
#         x = x.permute(0, 2, 1)
#         x = self.fc0(x)
#         x = x.permute(0, 2, 1)

#         x1 = self.conv0(x)
#         x2 = self.w0(x)
#         x = self.bn0(x1 + x2)
#         x = F.relu(x)
#         x1 = self.conv1(x)
#         x2 = self.w1(x)
#         x = self.bn1(x1 + x2)
#         x = F.relu(x)
#         x1 = self.conv2(x)
#         x2 = self.w2(x)
#         x = self.bn2(x1 + x2)
#         x = F.relu(x)
#         x1 = self.conv3(x)
#         x2 = self.w3(x)
#         x = self.bn3(x1 + x2)

#         x = x.permute(0, 2, 1)
#         x = self.fc1(x)
#         x = F.relu(x)
#         x = self.fc2(x)
#         return x


# class FNO1d(nn.Module):
#     def __init__(self, modes, width):
#         super(FNO1d, self).__init__()

#         self.conv1 = SimpleBlock1d(modes, width)

#     def forward(self, x):
#         x = self.conv1(x)
#         return x.squeeze()


# class DualOutputFNO(nn.Module):
#     def __init__(self, modes=128, width=128, n_layers=8, input_dim=1000):
#         super().__init__()
#         self.input_dim = input_dim
#         self.fno_net = FNO1d(
#             n_modes_height=modes,
#             in_channels=1,
#             out_channels=2,
#             hidden_channels=width,
#             n_layers=n_layers,
#         )

#     def forward(self, x):
#         # x: (batch, s) → add spatial dim and channel
#         x = x.unsqueeze(-1)  # (B, s) → (B, s, 1)
#         x = x.permute(0, 2, 1)  # (B, 1, s) — match FNO expected format

#         out = self.fno_net(x)  # (B, 2, s)
#         out = out.permute(0, 2, 1)  # (B, s, 2)

#         y_res = out[:, :, 0]
#         y_nrb = out[:, :, 1]
#         return y_res, y_nrb


# class DualOutputAutoencoder(nn.Module):
#     def __init__(self, input_len):
#         super().__init__()

#         self.encoder = nn.Sequential(
#             nn.Conv1d(1, 32, kernel_size=5, stride=2, padding=2),
#             nn.ReLU(),
#             nn.Conv1d(32, 64, kernel_size=5, stride=2, padding=2),
#             nn.ReLU(),
#             nn.Conv1d(64, 128, kernel_size=5, stride=2, padding=2),
#             nn.ReLU(),
#         )

#         self.bottleneck = nn.Sequential(nn.Conv1d(128, 128, kernel_size=3, padding=1), nn.ReLU())

#         self.decoder_raman = nn.Sequential(
#             nn.ConvTranspose1d(128, 64, kernel_size=4, stride=2, padding=1),
#             nn.ReLU(),
#             nn.ConvTranspose1d(64, 32, kernel_size=4, stride=2, padding=1),
#             nn.ReLU(),
#             nn.ConvTranspose1d(32, 1, kernel_size=4, stride=2, padding=1),
#             nn.Sigmoid(),
#         )

#         self.decoder_nrb = nn.Sequential(
#             nn.ConvTranspose1d(128, 64, kernel_size=4, stride=2, padding=1),
#             nn.ReLU(),
#             nn.ConvTranspose1d(64, 32, kernel_size=4, stride=2, padding=1),
#             nn.ReLU(),
#             nn.ConvTranspose1d(32, 1, kernel_size=4, stride=2, padding=1),
#             nn.Sigmoid(),
#         )

#     def forward(self, x):
#         x = x.unsqueeze(1)  # (B, 1, T)

#         encoded = self.encoder(x)
#         bottleneck = self.bottleneck(encoded)

#         out_res = self.decoder_raman(bottleneck).squeeze(1)
#         out_nrb = self.decoder_nrb(bottleneck).squeeze(1)

#         # Resize to original length if needed
#         orig_len = x.shape[-1]
#         out_res = F.interpolate(out_res.unsqueeze(1), size=orig_len, mode="linear", align_corners=False).squeeze(1)
#         out_nrb = F.interpolate(out_nrb.unsqueeze(1), size=orig_len, mode="linear", align_corners=False).squeeze(1)

#         return out_res, out_nrb
