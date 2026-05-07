"""
Code modified from the MoCo v3 public repository
"""

import argparse
import builtins
import math
import os
import random
import shutil
import time
import warnings
from functools import partial
import wandb

import torch
import torch.nn as nn
import torch.nn.parallel
import torch.backends.cudnn as cudnn
import torch.distributed as dist
import torch.optim
import torch.multiprocessing as mp
import torch.utils.data
import torch.utils.data.distributed
import torchvision.transforms as transforms
import torchvision.datasets as datasets
import torchvision.models as torchvision_models
from torch.utils.tensorboard import SummaryWriter

import spacetorch.variants.assets.moco.builder as builder
import spacetorch.variants.assets.moco.loader as loader
# import spacetorch.variants.assets.moco.optimizer as optimizer
import spacetorch.variants.assets.moco.optimizer as moco_optim
import spacetorch.variants.assets.moco.vits as vits
from pathlib import Path
import os


torchvision_model_names = sorted(name for name in torchvision_models.__dict__
    if name.islower() and not name.startswith("__")
    and callable(torchvision_models.__dict__[name]))

model_names = ['vit_small', 'vit_base', 'vit_conv_small', 'vit_conv_base'] + torchvision_model_names

parser = argparse.ArgumentParser(description='MoCo ImageNet Pre-Training')
parser.add_argument('data', metavar='DIR',
                    help='path to dataset')
parser.add_argument('-a', '--arch', metavar='ARCH', default='resnet50',
                    choices=model_names,
                    help='model architecture: ' +
                        ' | '.join(model_names) +
                        ' (default: resnet50)')
parser.add_argument('-j', '--workers', default=32, type=int, metavar='N',
                    help='number of data loading workers (default: 32)')
parser.add_argument('--epochs', default=100, type=int, metavar='N',
                    help='number of total epochs to run')
parser.add_argument('--start-epoch', default=0, type=int, metavar='N',
                    help='manual epoch number (useful on restarts)')
parser.add_argument('-b', '--batch-size', default=4096, type=int,
                    metavar='N',
                    help='mini-batch size (default: 4096), this is the total '
                         'batch size of all GPUs on all nodes when '
                         'using Data Parallel or Distributed Data Parallel')
parser.add_argument('--lr', '--learning-rate', default=0.6, type=float,
                    metavar='LR', help='initial (base) learning rate', dest='lr')
parser.add_argument('--momentum', default=0.9, type=float, metavar='M',
                    help='momentum')
parser.add_argument('--wd', '--weight-decay', default=1e-6, type=float,
                    metavar='W', help='weight decay (default: 1e-6)',
                    dest='weight_decay')
parser.add_argument('-p', '--print-freq', default=10, type=int,
                    metavar='N', help='print frequency (default: 10)')
parser.add_argument('--resume', default='', type=str, metavar='PATH',
                    help='path to latest checkpoint (default: none)')
parser.add_argument('--world-size', default=-1, type=int,
                    help='number of nodes for distributed training')
parser.add_argument('--rank', default=-1, type=int,
                    help='node rank for distributed training')
parser.add_argument('--dist-url', default='tcp://224.66.41.62:23456', type=str,
                    help='url used to set up distributed training')
parser.add_argument('--dist-backend', default='nccl', type=str,
                    help='distributed backend')
parser.add_argument('--seed', default=None, type=int,
                    help='seed for initializing training. ')
parser.add_argument('--gpu', default=None, type=int,
                    help='GPU id to use.')
parser.add_argument('--multiprocessing-distributed', action='store_true',
                    help='Use multi-processing distributed training to launch '
                         'N processes per node, which has N GPUs. This is the '
                         'fastest way to use PyTorch for either single node or '
                         'multi node data parallel training')

# moco specific configs:
parser.add_argument('--moco-dim', default=256, type=int,
                    help='feature dimension (default: 256)')
parser.add_argument('--moco-mlp-dim', default=4096, type=int,
                    help='hidden dimension in MLPs (default: 4096)')
parser.add_argument('--moco-m', default=0.99, type=float,
                    help='moco momentum of updating momentum encoder (default: 0.99)')
parser.add_argument('--moco-m-cos', action='store_true',
                    help='gradually increase moco momentum to 1 with a '
                         'half-cycle cosine schedule')
parser.add_argument('--moco-t', default=1.0, type=float,
                    help='softmax temperature (default: 1.0)')

# vit specific configs:
parser.add_argument('--stop-grad-conv1', action='store_true',
                    help='stop-grad after first conv, or patch embedding')

# other upgrades
parser.add_argument('--optimizer', default='lars', type=str,
                    choices=['lars', 'adamw'],
                    help='optimizer used (default: lars)')
parser.add_argument('--warmup-epochs', default=10, type=int, metavar='N',
                    help='number of warmup epochs')
parser.add_argument('--crop-min', default=0.08, type=float,
                    help='minimum scale for random cropping (default: 0.08)')
parser.add_argument(
    "--wandb",
    action="store_true",
    help="Enable Weights & Biases logging"
)


def main():
    args = parser.parse_args()

    if args.seed is not None:
        random.seed(args.seed)
        torch.manual_seed(args.seed)
        cudnn.deterministic = True
        warnings.warn('You have chosen to seed training. '
                      'This will turn on the CUDNN deterministic setting, '
                      'which can slow down your training considerably! '
                      'You may see unexpected behavior when restarting '
                      'from checkpoints.')

    if args.gpu is not None:
        warnings.warn('You have chosen a specific GPU. This will completely '
                      'disable data parallelism.')

    if args.dist_url == "env://" and args.world_size == -1:
        args.world_size = int(os.environ["WORLD_SIZE"])

    args.distributed = args.world_size > 1 or args.multiprocessing_distributed

    ngpus_per_node = torch.cuda.device_count()
    if args.multiprocessing_distributed:
        # Since we have ngpus_per_node processes per node, the total world_size
        # needs to be adjusted accordingly
        args.world_size = ngpus_per_node * args.world_size
        # Use torch.multiprocessing.spawn to launch distributed processes: the
        # main_worker process function
        mp.spawn(main_worker, nprocs=ngpus_per_node, args=(ngpus_per_node, args))
    else:
        # Simply call main_worker function
        main_worker(args.gpu, ngpus_per_node, args)

# ============================================================
# SpaceTorch entrypoint (NEW)
# ============================================================

def spacetorch_main(cfg, SpatialWrapper, spacetorch_args, positions, layernames):
    """
    Entry point for SpaceTorch training.
    """
    cfg.distributed = True
    cfg.multiprocessing_distributed = True

    ngpus_per_node = torch.cuda.device_count()
    cfg.world_size = ngpus_per_node
    cfg.rank = 0
    cfg.output_dir = str(cfg.output_dir)
    cfg.dist_url = getattr(cfg, "dist_url", None) or "tcp://127.0.0.1:29531"
    cfg.dist_url = "tcp://127.0.0.1:29531"

    cfg.dist_backend = getattr(cfg, "dist_backend", "nccl")
    print("[DEBUG spacetorch_main] dist_url =", cfg.dist_url)
    # # ---- ADD THIS ----
    # if not getattr(cfg, "dist_url", None):
    #     cfg.dist_url = "tcp://127.0.0.1:29500"
    # if not getattr(cfg, "dist_backend", None):
    #     cfg.dist_backend = "nccl"
    # # ------------------


    mp.spawn(
        main_worker,
        nprocs=ngpus_per_node,
        args=(ngpus_per_node, cfg, SpatialWrapper, spacetorch_args, positions, layernames),
    )


# def main_worker(gpu, ngpus_per_node, args):
def main_worker(gpu, ngpus_per_node, args,
                SpatialWrapper=None,
                spacetorch_args=None,
                positions=None,
                layernames=None):
    args.gpu = gpu

    # suppress printing if not first GPU on each node
    if args.multiprocessing_distributed and (args.gpu != 0 or args.rank != 0):
        def print_pass(*args):
            pass
        builtins.print = print_pass

    if args.gpu is not None:
        print("Use GPU: {} for training".format(args.gpu))
    # ---- ensure output_dir is available (SpaceTorch → MoCo bridge) ----
    assert hasattr(args, "output_dir"), "output_dir missing in MoCo worker"
    args.output_dir = str(args.output_dir)
    os.makedirs(args.output_dir, exist_ok=True)


    args.output_dir = str(args.output_dir)
    os.makedirs(args.output_dir, exist_ok=True)
    # ------------------------------------------------------------------

    if args.distributed:
        if args.dist_url == "env://" and args.rank == -1:
            args.rank = int(os.environ["RANK"])
        if args.multiprocessing_distributed:
            # For multiprocessing distributed training, rank needs to be the
            # global rank among all the processes
            args.rank = args.rank * ngpus_per_node + gpu
        # dist.init_process_group(backend=args.dist_backend, init_method=args.dist_url,
        #                         world_size=args.world_size, rank=args.rank)
        dist.init_process_group(
            backend=args.dist_backend,
            init_method=args.dist_url,
            world_size=args.world_size,
            rank=args.rank,
        )
        torch.cuda.set_device(args.gpu)
        dist.barrier()


        torch.distributed.barrier()
    
    # =========================
    # W&B INIT (rank 0 only)
    # =========================
    use_wandb = (args.rank == 0) and getattr(args, "wandb", False)

    if use_wandb:
        wandb.init(
            project="spacetorch-moco",
            name=f"{args.arch}_mocov3",
            config=vars(args) if hasattr(args, "__dict__") else None,
        )


    # create model
    # print("=> creating model '{}'".format(args.arch))
    # if args.arch.startswith('vit'):
    #     model = builder.MoCo_ViT(
    #         partial(vits.__dict__[args.arch], stop_grad_conv1=args.stop_grad_conv1),
    #         args.moco_dim, args.moco_mlp_dim, args.moco_t)
    # else:
    #     model = builder.MoCo_ResNet(
    #         partial(torchvision_models.__dict__[args.arch], zero_init_residual=True), 
    #         args.moco_dim, args.moco_mlp_dim, args.moco_t)
    print("=> creating model '{}'".format(args.arch))

    if args.arch.startswith('vit'):
        base_model = builder.MoCo_ViT(
            partial(vits.__dict__[args.arch], stop_grad_conv1=args.stop_grad_conv1),
            args.moco_dim, args.moco_mlp_dim, args.moco_t)
    else:
        base_model = builder.MoCo_ResNet(
            partial(torchvision_models.__dict__[args.arch], zero_init_residual=True),
            args.moco_dim, args.moco_mlp_dim, args.moco_t)

    # ---- SpaceTorch wrapper ----
    if SpatialWrapper is not None:
        model = SpatialWrapper(
            base_model,
            spacetorch_args,
            positions,
            layernames
        )
    else:
        model = base_model


    # infer learning rate before changing batch size
    # args.lr = args.lr * args.batch_size / 256
    if not args.resume:
        # args.lr = args.lr * args.batch_size / 256
        pass
    else:
        print(f"[RESUME] Keeping LR from checkpoint, base lr = {args.lr}")
    if args.rank == 0:
        print(
            f"[LR CHECK] base_lr={args.lr:.4f}, "
            f"global_batch={args.batch_size * args.world_size}, "
            f"per_gpu_batch={args.batch_size}"
        )
    if not torch.cuda.is_available():
        print('using CPU, this will be slow')
    elif args.distributed:
        # apply SyncBN
        model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
        # For multiprocessing distributed, DistributedDataParallel constructor
        # should always set the single device scope, otherwise,
        # DistributedDataParallel will use all available devices.
        if args.gpu is not None:
            torch.cuda.set_device(args.gpu)
            model.cuda(args.gpu)
            # When using a single GPU per process and per
            # DistributedDataParallel, we need to divide the batch size
            # ourselves based on the total number of GPUs we have
            args.batch_size = int(args.batch_size / args.world_size)
            if args.rank == 0:
                print(
                    f"[LR CHECK] base_lr={args.lr:.4f}, "
                    f"global_batch={args.batch_size * args.world_size}, "
                    f"per_gpu_batch={args.batch_size}"
                )

            args.workers = int((args.workers + ngpus_per_node - 1) / ngpus_per_node)
            model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[args.gpu])
        else:
            model.cuda()
            # DistributedDataParallel will divide and allocate batch_size to all
            # available GPUs if device_ids are not set
            model = torch.nn.parallel.DistributedDataParallel(model)
    elif args.gpu is not None:
        torch.cuda.set_device(args.gpu)
        model = model.cuda(args.gpu)
        # comment out the following line for debugging
        raise NotImplementedError("Only DistributedDataParallel is supported.")
    else:
        # AllGather/rank implementation in this code only supports DistributedDataParallel.
        raise NotImplementedError("Only DistributedDataParallel is supported.")
    print(model) # print model after SyncBatchNorm

    # if args.optimizer == 'lars':
    #     optimizer = optimizer.LARS(model.parameters(), args.lr,
    #                                     weight_decay=args.weight_decay,
    #                                     momentum=args.momentum)
    # elif args.optimizer == 'adamw':
    #     optimizer = torch.optim.AdamW(model.parameters(), args.lr,
    #                             weight_decay=args.weight_decay)
    if args.optimizer == 'lars':
        optim = moco_optim.LARS(
            model.parameters(),
            args.lr,
            weight_decay=args.weight_decay,
            momentum=args.momentum
        )
    elif args.optimizer == 'adamw':
        optim = torch.optim.AdamW(
            model.parameters(),
            args.lr,
            weight_decay=args.weight_decay
        )
    else:
        raise ValueError(f"Unknown optimizer: {args.optimizer}")


        
    scaler = torch.cuda.amp.GradScaler()
    summary_writer = SummaryWriter() if args.rank == 0 else None

    # optionally resume from a checkpoint
    if args.resume:
        if os.path.isfile(args.resume):
            print("=> loading checkpoint '{}'".format(args.resume))
            if args.gpu is None:
                checkpoint = torch.load(args.resume)
            else:
                # Map model to be loaded to specified single gpu.
                loc = 'cuda:{}'.format(args.gpu)
                checkpoint = torch.load(args.resume, map_location=loc)
            args.start_epoch = checkpoint['epoch']
            model.load_state_dict(checkpoint['state_dict'])
            # skip optimizer/scaler state — code may have changed since checkpoint
            print("=> loaded checkpoint '{}' (epoch {}, weights only)"
                  .format(args.resume, checkpoint['epoch']))
        else:
            print("=> no checkpoint found at '{}'".format(args.resume))

    cudnn.benchmark = True

    # Data loading code
    traindir = os.path.join(args.data, 'train')
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                     std=[0.229, 0.224, 0.225])

    # follow BYOL's augmentation recipe: https://arxiv.org/abs/2006.07733
    augmentation1 = [
        transforms.RandomResizedCrop(224, scale=(args.crop_min, 1.)),
        transforms.RandomApply([
            transforms.ColorJitter(0.4, 0.4, 0.2, 0.1)  # not strengthened
        ], p=0.8),
        transforms.RandomGrayscale(p=0.2),
        transforms.RandomApply([loader.GaussianBlur([.1, 2.])], p=1.0),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        normalize
    ]

    augmentation2 = [
        transforms.RandomResizedCrop(224, scale=(args.crop_min, 1.)),
        transforms.RandomApply([
            transforms.ColorJitter(0.4, 0.4, 0.2, 0.1)  # not strengthened
        ], p=0.8),
        transforms.RandomGrayscale(p=0.2),
        transforms.RandomApply([loader.GaussianBlur([.1, 2.])], p=0.1),
        transforms.RandomApply([loader.Solarize()], p=0.2),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        normalize
    ]

    train_dataset = datasets.ImageFolder(
        traindir,
        loader.TwoCropsTransform(transforms.Compose(augmentation1), 
                                      transforms.Compose(augmentation2)))

    if args.distributed:
        train_sampler = torch.utils.data.distributed.DistributedSampler(train_dataset)
    else:
        train_sampler = None

    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=(train_sampler is None),
        num_workers=args.workers, pin_memory=True, sampler=train_sampler, drop_last=True)

    for epoch in range(args.start_epoch, args.epochs):
        if args.distributed:
            train_sampler.set_epoch(epoch)

        # train for one epoch
        train(train_loader, model, optim, scaler, summary_writer, epoch, args)

        if not args.multiprocessing_distributed or (args.multiprocessing_distributed
                and args.rank == 0): # only the first GPU saves checkpoint
            ckpt_path = Path(args.output_dir) / f"checkpoint_{epoch:04d}.pth.tar"

            save_checkpoint({
                'epoch': epoch + 1,
                'arch': args.arch,
                'state_dict': model.state_dict(),
                'optimizer' : optim.state_dict(),
                'scaler': scaler.state_dict(),
            }, is_best=False, filename=str(ckpt_path))

    if args.rank == 0:
        summary_writer.close()

def train(train_loader, model, optim, scaler, summary_writer, epoch, args):
    batch_time = AverageMeter('Time', ':6.3f')
    data_time = AverageMeter('Data', ':6.3f')
    learning_rates = AverageMeter('LR', ':.4e')
    losses = AverageMeter('Loss', ':.4e')
    spatial_losses = AverageMeter('SpatialLoss', ':.4e')  # ADD: track spatial loss
    task_losses = AverageMeter('TaskLoss', ':.4e')        # ADD: track task loss
    progress = ProgressMeter(
        len(train_loader),
        [batch_time, data_time, learning_rates, losses, task_losses, spatial_losses],
        prefix="Epoch: [{}]".format(epoch))

    model.train()

    end = time.time()
    iters_per_epoch = len(train_loader)
    moco_m = args.moco_m

    for i, (images, _) in enumerate(train_loader):
        data_time.update(time.time() - end)

        if args.rank == 0 and i == 0:
            print(f"[OPTIM CHECK] epoch={epoch}, optimizer_lr={optim.param_groups[0]['lr']:.6f}")

        lr = adjust_learning_rate(optim, epoch + i / iters_per_epoch, args)
        learning_rates.update(lr)
        if args.moco_m_cos:
            moco_m = adjust_moco_momentum(epoch + i / iters_per_epoch, args)

        if args.gpu is not None:
            images[0] = images[0].cuda(args.gpu, non_blocking=True)
            images[1] = images[1].cuda(args.gpu, non_blocking=True)

        # FIX 1: compute ALL losses inside autocast together
        with torch.cuda.amp.autocast(True):
            loss, spatial_outputs = model(images[0], images[1], moco_m)
            joint_loss = model.module.get_joint_loss((loss, spatial_outputs))  # ← moved inside

        joint_loss_val = joint_loss.item()
        if math.isnan(joint_loss_val) or math.isinf(joint_loss_val):
            print(f"[rank {args.rank}] NaN/Inf loss at epoch {epoch} iter {i}, skipping batch")
            optim.zero_grad()
            scaler.update()  # reduce scale factor so next batch doesn't overflow
            continue

        # FIX 2: log joint_loss, not just task loss
        losses.update(joint_loss_val, images[0].size(0))
        task_losses.update(loss.item(), images[0].size(0))
        if torch.is_tensor(spatial_outputs):
            spatial_losses.update(spatial_outputs.item(), images[0].size(0))

        global_step = epoch * iters_per_epoch + i

        if args.rank == 0:
            summary_writer.add_scalar("loss/joint", joint_loss_val, global_step)
            summary_writer.add_scalar("loss/task", loss.item(), global_step)
            if torch.is_tensor(spatial_outputs):
                summary_writer.add_scalar("loss/spatial", spatial_outputs.item(), global_step)

        # FIX 3: log all three losses to W&B
        if args.rank == 0 and getattr(args, "wandb", False):
            log_dict = {
                "train/task_loss": loss.item(),
                "train/joint_loss": joint_loss_val,
                "train/lr": optim.param_groups[0]["lr"],
            }
            if torch.is_tensor(spatial_outputs):
                log_dict["train/spatial_loss"] = spatial_outputs.item()
            wandb.log(log_dict, step=global_step)

        # FIX 4: zero_grad → backward → step (clean order)
        optim.zero_grad()
        scaler.scale(joint_loss).backward()
        scaler.unscale_(optim)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optim)
        scaler.update()

        batch_time.update(time.time() - end)
        end = time.time()

        if i % args.print_freq == 0:
            progress.display(i)


def save_checkpoint(state, is_best, filename='checkpoint.pth.tar'):
    torch.save(state, filename)
    if is_best:
        shutil.copyfile(filename, 'model_best.pth.tar')


class AverageMeter(object):
    """Computes and stores the average and current value"""
    def __init__(self, name, fmt=':f'):
        self.name = name
        self.fmt = fmt
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

    def __str__(self):
        fmtstr = '{name} {val' + self.fmt + '} ({avg' + self.fmt + '})'
        return fmtstr.format(**self.__dict__)


class ProgressMeter(object):
    def __init__(self, num_batches, meters, prefix=""):
        self.batch_fmtstr = self._get_batch_fmtstr(num_batches)
        self.meters = meters
        self.prefix = prefix

    def display(self, batch):
        entries = [self.prefix + self.batch_fmtstr.format(batch)]
        entries += [str(meter) for meter in self.meters]
        print('\t'.join(entries))

    def _get_batch_fmtstr(self, num_batches):
        num_digits = len(str(num_batches // 1))
        fmt = '{:' + str(num_digits) + 'd}'
        return '[' + fmt + '/' + fmt.format(num_batches) + ']'


def adjust_learning_rate(optimizer, epoch, args):
    """Decays the learning rate with half-cycle cosine after warmup"""
    if epoch < args.warmup_epochs:
        lr = args.lr * epoch / args.warmup_epochs 
    else:
        lr = args.lr * 0.5 * (1. + math.cos(math.pi * (epoch - args.warmup_epochs) / (args.epochs - args.warmup_epochs)))
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr
    return lr


def adjust_moco_momentum(epoch, args):
    """Adjust moco momentum based on current epoch"""
    m = 1. - 0.5 * (1. + math.cos(math.pi * epoch / args.epochs)) * (1. - args.moco_m)
    return m


if __name__ == '__main__':
    main()
