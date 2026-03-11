import spconv.pytorch as spconv
import torch.nn as nn

from model.basemodel import GDBlock


def post_act_block(
    in_channels,
    out_channels,
    kernel_size,
    indice_key=None,
    stride=1,
    padding=0,
    conv_type='subm',
    norm_fn=None,
    algo=None,
    dilations=[1, 2, 3, 4],
    ad_channels=16,
    use_gd_conv=True,
):
    if conv_type == 'subm':
        conv = spconv.SubMConv3d(
            in_channels,
            out_channels,
            kernel_size,
            bias=False,
            indice_key=indice_key,
            algo=algo,
        )
    elif conv_type == 'spconv':
        conv = spconv.SparseConv3d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            bias=False,
            indice_key=indice_key,
            algo=algo,
        )
    elif conv_type == 'inverseconv':
        conv = spconv.SparseInverseConv3d(
            in_channels,
            out_channels,
            kernel_size,
            indice_key=indice_key,
            bias=False,
            algo=algo,
        )
    elif conv_type == 'gd':
        conv = GDBlock(
            in_channels,
            out_channels,
            kernel_size,
            stride,
            norm_fn,
            dilations=dilations,
            indice_key=indice_key,
            bias=False,
            ad_channels=ad_channels,
            use_gd_conv=use_gd_conv,
        )
    else:
        raise NotImplementedError

    return spconv.SparseSequential(
        conv,
        norm_fn(out_channels),
        nn.ReLU(),
    )


class SparseBasicBlock(spconv.SparseModule):
    expansion = 1

    def __init__(self, inplanes, planes, stride=1, downsample=None, indice_key=None, norm_fn=None):
        super().__init__()
        self.conv1 = spconv.SubMConv3d(
            inplanes,
            planes,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False,
            indice_key=indice_key,
        )
        self.bn1 = norm_fn(planes)
        self.relu = nn.ReLU()
        self.conv2 = spconv.SubMConv3d(
            planes,
            planes,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
            indice_key=indice_key,
        )
        self.bn2 = norm_fn(planes)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        identity = x.features
        assert x.features.dim() == 2, f"x.features.dim()={x.features.dim()}"

        out = self.conv1(x)
        out = out.replace_feature(self.bn1(out.features))
        out = out.replace_feature(self.relu(out.features))

        out = self.conv2(out)
        out = out.replace_feature(self.bn2(out.features))

        if self.downsample is not None:
            identity = self.downsample(x)

        out = out.replace_feature(out.features + identity)
        out = out.replace_feature(self.relu(out.features))
        return out
