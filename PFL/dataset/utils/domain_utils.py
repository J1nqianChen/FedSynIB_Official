import os
import torch
from torchvision import transforms
from torchvision.datasets import MNIST, USPS, SVHN, ImageFolder
from torch.utils.data import ConcatDataset

def load_domain_dataset(dataset_name: str, root: str = "./data"):
    """
    加载 FedHEAL 所用任一数据集（train+test）并返回 transform 后的完整 (x, y)。
    支持：MNIST, USPS, SVHN, SYN, Amazon, Webcam, DSLR, Caltech

    Returns:
        x_all: Tensor [N, 3, 32, 32]
        y_all: Tensor [N]
    """
    name = dataset_name.lower()

    # 单通道图像（灰度）转换为 RGB 后进行 Normalize
    single_channel_transform = transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.RandomCrop(32, padding=4),
        transforms.ToTensor(),
        transforms.Lambda(lambda x: x.repeat(3, 1, 1)),  # 灰度图复制为3通道
        transforms.Normalize((0.485, 0.456, 0.406),
                             (0.229, 0.224, 0.225))
    ])

    # RGB 图像直接 Normalize
    color_image_transform = transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.RandomCrop(32, padding=4),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406),
                             (0.229, 0.224, 0.225))
    ])

    if name == "mnist":
        ds1 = MNIST(root, train=True, transform=single_channel_transform, download=True)
        ds2 = MNIST(root, train=False, transform=single_channel_transform, download=True)
        dataset = ConcatDataset([ds1, ds2])

    elif name == "usps":
        ds1 = USPS(root, train=True, transform=single_channel_transform, download=True)
        ds2 = USPS(root, train=False, transform=single_channel_transform, download=True)
        dataset = ConcatDataset([ds1, ds2])

    elif name == "svhn":
        ds1 = SVHN(root, split='train', transform=single_channel_transform, download=True)
        ds2 = SVHN(root, split='test', transform=single_channel_transform, download=True)
        dataset = ConcatDataset([ds1, ds2])

    elif name == "syn":
        syn_path = os.path.join(root, "syn")
        if not os.path.isdir(syn_path):
            raise FileNotFoundError(f"目录 {syn_path} 不存在。请手动下载 SYN 数据到该目录。")
        dataset = ImageFolder(syn_path, transform=single_channel_transform)

    elif name in ["amazon", "webcam", "dslr", "caltech"]:
        domain_path = os.path.join(root, "office_caltech_10", name)
        if not os.path.isdir(domain_path):
            raise FileNotFoundError(f"目录 {domain_path} 不存在。请确保 Office-Caltech 数据已放置正确。")
        dataset = ImageFolder(domain_path, transform=color_image_transform)

    else:
        raise ValueError(f"暂不支持的数据集名称：{dataset_name}")

    # 拼接所有图像与标签
    x_all, y_all = [], []
    for img, label in dataset:
        x_all.append(img.unsqueeze(0))
        y_all.append(torch.tensor(label).unsqueeze(0))

    x_all = torch.cat(x_all, dim=0)
    y_all = torch.cat(y_all, dim=0)

    return x_all, y_all
