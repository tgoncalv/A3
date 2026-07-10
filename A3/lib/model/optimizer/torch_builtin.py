import torch

Adam = torch.optim.Adam
AdamW = torch.optim.AdamW
SGD = torch.optim.SGD

LinearLR = torch.optim.lr_scheduler.LinearLR
StepLR = torch.optim.lr_scheduler.StepLR
ReduceLROnPlateau = torch.optim.lr_scheduler.ReduceLROnPlateau
CosineAnnealingLR = torch.optim.lr_scheduler.CosineAnnealingLR
CosineAnnealingWarmRestarts = (
    torch.optim.lr_scheduler.CosineAnnealingWarmRestarts
)
MultiStepLR = torch.optim.lr_scheduler.MultiStepLR
