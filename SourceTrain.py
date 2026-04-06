from typing import List, Dict
import argparse
import datetime
import time
import random
import numpy as np
import torch.backends.cudnn as cudnn
import torch.distributed as dist
from timm.utils import accuracy, AverageMeter
from tqdm import tqdm

from configs.config import get_config
from data import *
from models.model import *
from models.swin_transformer import SwinTransformer
from utils.util import *
try:
    from apex import amp
except ImportError:
    amp = None
import warnings
import time
#warnings.filterwarnings('ignore')

def save_sourcemodel_weights(model: nn.Module, domain: str, save_dir: str = './source_model_weight'):
    os.makedirs(save_dir, exist_ok=True)
    bottleneck_dict = model.module.source_bottleneck.state_dict()
    backbone_dict = model.module.source_backbone.state_dict()
    clf_dict = model.module.source_clf.state_dict()
    torch.save(backbone_dict, f"{save_dir}/{domain}_backbone.pth")
    torch.save(bottleneck_dict, f"{save_dir}/{domain}_bottleneck.pth")
    torch.save(clf_dict, f"{save_dir}/{domain}_clf.pth")

def inv_lr_scheduler(optimizer, iter_num, power=0.75, gamma=0.001, lr=0.001):
    lr = lr * (1 + gamma * iter_num) ** (-power)
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr * param_group['lr_mult']
    return optimizer

def set_train(modellis:List[nn.Module]):
    for i in modellis:
        i.module.train()

def set_eval(modellis:List[nn.Module]):
    for i in modellis:
        i.module.eval()

def set_weight_decay(path_adapter:nn.Module, config):
    param_group = []
    for k, v in path_adapter.named_parameters():
        if k.startswith(('source_backbone')) or k.startswith(('source_bottleneck')):
            param_group += [{'params':v, 'lr':config.TRAIN.BASE_LR * config.TRAIN.DECAY1, 'lr_mult':1, 'name':k}]
        elif k.startswith(('source_clf')):
            param_group += [{'params':v, 'lr':config.TRAIN.BASE_LR * config.TRAIN.DECAY1, 'lr_mult':1, 'name':k}]
        else:
            v.requires_grad = False
    return param_group

def parse_option():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cfg', type=str,
                        default="configs/swin_ens.yaml",
                        metavar="FILE", help='path to config file', )
    parser.add_argument(
        "--opts",
        help="Modify config options by adding 'KEY VALUE' pairs. ",
        default=None,
        nargs='+',
    )

    # easy config modification
    parser.add_argument('--batch-size', type=int, default=8, help="batch size for single GPU")
    parser.add_argument('--devices', type=int, default=0, help="device IDs")  #显卡的卡号，0号1号卡，设备
    parser.add_argument('--dataset', type=str, default='PU(FFT)',#数据集
                        choices=['office31', 'office_home', 'VisDA', 'domainnet','office_caltech_10','PUtrainImage','PU(FFT)'], help='dataset used')
    parser.add_argument('--data-root-path', type=str, default='dataset/', help='path to dataset txt files')
    # parser.add_argument('--source', type=str, default='', help='source name')
    parser.add_argument('--source', type=str, default='N15_M01_F10', help='source name', )
    parser.add_argument('--target', type=str, default='None', help='target name', )
    parser.add_argument('--cache-mode', type=str, default='part', choices=['no', 'full', 'part'],
                        help='no: no cache, '
                             'full: cache all data, '
                             'part: sharding the dataset into nonoverlapping pieces and only cache one piece')
    parser.add_argument('--resume', help='resume from checkpoint')
    parser.add_argument('--use-checkpoint', action='store_true',
                        help="whether to use gradient checkpointing to save memory")
    parser.add_argument('--amp-opt-level', type=str, default='O1', choices=['O0', 'O1', 'O2'],
                        help='mixed precision opt level, if O0, no amp is used')
    parser.add_argument('--output', default='my', type=str, metavar='PATH',
                        help='root of output folder, the full path is <output>/<model_name>/<tag> (default: output)')
    parser.add_argument('--tag', help='tag of experiment')
    parser.add_argument('--alpha', type=float, default=.1, help='hyper-parameters alpha')#超参数，效果不好调参
    parser.add_argument('--beta', type=float, default=.2, help='hyper-parameters beta')#超参数，效果不好调参
    parser.add_argument('--log', default='log/', help='log path')
    parser.add_argument('--head_lr_ratio', type=float, default=3, help='hyper-parameters head lr')#效果不好调参
    parser.add_argument('--eval', action='store_true', help='Perform evaluation only')
    parser.add_argument('--sourceOnly', action='store_true', default=False, help='Perform source training only')
    # distributed training
    parser.add_argument("--local_rank", nargs="+", type=int,
                        help='local rank for DistributedDataParallel', default=0)
    parser.add_argument('--epochs', type=int, default=1)
    parser.add_argument('--class_num', default=9, type=int)
    parser.add_argument('--file', default='0', type=str)
    parser.add_argument('--lr', default=0, type=float)#效果不好调参
    parser.add_argument('--decay1', default=0, type=float)#效果不好调参
    parser.add_argument('--decay2', default=0, type=float)#效果不好调参
    parser.add_argument('--sem_loss', default=0, type=float)
    parser.add_argument('--seed', default=996, type=int)#效果不好调参
    parser.add_argument('--false', default=0, type=int)

    args, unparsed = parser.parse_known_args()

    if args.false and args.file != 'false':
        raise ValueError("args.false={} while args.file={}".format(args.false, args.file))

    # domainnet
    args.output += '/{}/{}'.format(args.dataset, args.source)

    config = get_config(args)

    # 根据数据集选择适配的域索引函数
    if args.dataset == 'PUtrainImage':
        args.domain2idx, args.idx2domain = 'N09_M07_F10', 0
        args.class_num = 9
    elif args.dataset == 'PU(FFT)':
        args.domain2idx, args.idx2domain = 'N15_M01_F10', 0
        args.class_num = 9
    else:
        raise ValueError("Unsupported dataset: {}".format(args.dataset))

    return args, config

def main(config, args):
    config.defrost()
    config.TRAIN.MAX_ITER = 100000
    # if config.MODEL.TYPE == "Res50":
    #     # config.MODEL.NUM_FEATURES = int(config.MODEL.SWIN.EMBED_DIM * 2 ** (len(config.MODEL.SWIN.DEPTHS) - 1))
    model_type = {
        'backbone': Res50,               # 特征提取器
        'bottleneck': feat_bottleneck,   # 特征降维层
        'clf': feat_classifier,          # 分类器
    }
    model_param = {
        'backbone': dict(),
        'bottleneck': dict(feature_dim=2048),
        'clf': dict(class_num=args.class_num)
    }
    model_load = {
        'backbone': load_swin_backbone,
        'bottleneck': load_swin_bottleneck,
        'clf': load_swin_myclf,
    }
    # else:
    #     raise NotImplementedError()
    config.freeze()
    kwargs = {
        'model_type': model_type,
        'model_param': model_param,
    }
    logger.info(f"Creating base_model:{config.MODEL.TYPE}/{config.MODEL.NAME}")

    adapter = sourcemodel(kwargs).cuda()  # 创建适配器并将其移动到 GPU

    logger.info("======================================")
    logger.info("target: " + config.DATA.TARGET)
    logger.info("======================================")

    # 步骤8.3：设置参数分组和优化器
    parameters = set_weight_decay(adapter, config)
    optimizer = torch.optim.SGD(parameters, weight_decay=0, momentum=0.9)
    # 步骤8.4：混合精度训练初始化
    [adapter,], optimizer = amp.initialize([adapter,], optimizer, opt_level='O1')
    #     #     # opt_level 说明：
    #     #     # 'O0'：纯FP32训练（最稳定）
    #     #     # 'O1'：混合精度（推荐）← 您选择的
    #     #     # 'O2'：几乎全FP16（最快但可能不稳定）
    #     #     # 'O3'：纯FP16训练（最容易出问题）
    #     #     #我的代码中# 使用混合精度前：
    #     #     # - 训练速度：100 samples/sec
    #     #     # - GPU内存：8GB
    #     #     # - 准确率：92.1%
    #     #
    #     #     # 使用混合精度后：
    #     #     # - 训练速度：180 samples/sec ⬆️ 80%加速
    #     #     # - GPU内存：5GB ⬇️ 内存减少
    #     #     # - 准确率：92.0% （几乎不变）

    # 步骤8.5：分布式数据并行包装
    adapter = torch.nn.parallel.DistributedDataParallel(adapter, device_ids=[torch.cuda.current_device()], broadcast_buffers=False, find_unused_parameters=True)

    logger.info("================>Start training....................")

    start_time = time.time()
#重点  开始训练
    dsets, dset_loaders = build_source_loader(config, args)
    train_loader = dset_loaders['source_train']
    val_loader = dset_loaders['val']
    # 开始训练
    for epoch in tqdm(range(args.epochs), total=args.epochs, desc="Training Progress", dynamic_ncols=True, leave=True):
        # 训练单轮
        train_one_epoch(config, args, adapter, epoch, train_loader, optimizer)

        # 进行验证
        acc = val(adapter, val_loader)

        # 进一步更新 tqdm 描述信息
        logger.info("Epoch {}: acc={}".format(epoch, acc))

    # 打印总训练时间
    total_time = time.time() - start_time
    total_time_str = str(datetime.timedelta(seconds=int(total_time)))
    logger.info('Training time {}'.format(total_time_str))
    # if(acc >= 0.95):
    save_sourcemodel_weights(adapter, args.source, f'./source_model_weights/{args.dataset}')


def train_one_epoch(config, args, adapter, epoch, loader, optimizer: torch.optim.Optimizer):
    # all_centroid: NCL
    set_train([adapter])
    loss_meter_ps = AverageMeter()
    num_samples = len(loader.dataset)
    num_steps = num_samples // args.batch_size
    idx_gen = index_generator(num_samples, args.batch_size)
    dset = iter(loader)
    for idx, (data_idx, (datas, labels, _)) in tqdm(enumerate(zip(idx_gen, dset)), total=num_steps,
                                                    desc=f"Epoch: {epoch}", dynamic_ncols=True, leave=False):
        # 当前步骤的全局索引
        idx_step = epoch * num_steps + idx

        # 动态调整学习率
        optimizer = inv_lr_scheduler(optimizer, idx_step, lr=config.TRAIN.BASE_LR)

        # 如果批次仅包含一个样本，则跳过
        if len(data_idx) == 1:
            continue

        # 清零优化器梯度
        optimizer.zero_grad()

        # 通过适配器计算损失和预测的聚类标签
        loss, pred = adapter(datas, labels)

        # 🚨 兼容 AMP 和 非 AMP
        if config.AMP_OPT_LEVEL != "O0":
            with amp.scale_loss(loss, optimizer) as scaled_loss:
                scaled_loss.backward()  # 计算梯度
            # 如果启用了梯度裁剪，则执行梯度裁剪
            if config.TRAIN.CLIP_GRAD:
                torch.nn.utils.clip_grad_norm_(amp.master_params(optimizer), config.TRAIN.CLIP_GRAD)
        else:
            loss.backward()  # ✅ 禁用 AMP 时，直接反向传播

        # 更新优化器
        optimizer.step()

        # 同步 CUDA 操作，确保所有计算完成
        torch.cuda.synchronize()

        # 更新损失指标
        loss_meter_ps.update(loss.item(), len(data_idx))  # 累计损失值和样本数量

    # plot_waveforms(datas)
    if dist.get_rank() == 0:
        lr = optimizer.param_groups[0]['lr']
        logger.info(f'lr: {lr:.7f}\t'
                    f'loss_ps: {loss_meter_ps.avg:.3f}\t')


def val(adapter, loader):
    set_eval([adapter, ])
    n = len(loader.dataset)
    all_pred = torch.zeros(1, dtype=torch.long, device="cuda")  # 预分配张量
    all_label = torch.zeros(1, dtype=torch.long, device="cuda")  # 预分配张量
    with torch.no_grad():  # 禁用梯度计算以节省内存
        # 遍历每个训练步骤
        dset = iter(loader)
        for datas, labels, idx in dset:
            # 如果批次仅包含一个样本，则跳过
            if len(idx) == 1:
                continue
            all_label = torch.cat((all_label, labels.cuda()), 0)
            # 计算预测标签
            _, output = adapter(datas, labels)
            _, pred = torch.max(nn.Softmax(dim=1)(output), 1)
            all_pred = torch.cat((all_pred, pred), 0)

    # 计算分类准确率
    acc = (all_pred[1:] == all_label[1:]).sum() / n
    # 恢复模型为训练模式
    set_train([adapter, ])
    return acc

def index_generator(N, B, shuffle=True):
    # 批次索引生成器
    # 参数说明：
    # N: 样本总数
    # B: 批量大小
    # shuffle: 是否打乱样本顺序

    lis = list(range(N))
    if shuffle:
        random.shuffle(lis)

    # 计算总批次数量
    num_steps = N // B + 1 if N % B != 0 else N // B

    start, end = 0, B
    for i in range(num_steps):
        batch = lis[start:end]  # 提取当前批次的索引
        yield batch
        start = end
        end += B
        end = min(end, N)  # 确保索引范围不超出样本总数

if __name__ == '__main__':
    # 解析命令行参数和配置文件
    args, config = parse_option()

    # 导入多进程模块
    import torch.multiprocessing as mp

    # 如果 AMP（自动混合精度）优化等级不为 O0，则检查 amp 是否已安装
    if config.AMP_OPT_LEVEL != "O0":
        assert amp is not None, "amp not installed!"  # 确保 amp 库已安装

    # 设置多进程的启动方式为 'spawn'
    if mp.get_start_method(allow_none=True) is None:
        mp.set_start_method('spawn')

    # 获取当前进程的 rank（进程编号），通常由分布式训练框架环境变量 RANK 提供
    # rank = int(os.environ['RANK'])
    rank = int(os.environ.get('RANK', 0))

    # 获取 GPU 的总数量
    num_gpus = torch.cuda.device_count()

    #设置GPU设备
    local_rank = int(os.environ.get('LOCAL_RANK', 0))
    torch.cuda.set_device(local_rank)

    # world_size = int(os.environ.get('WORLD_SIZE', 1))
    # # 设置默认的 MASTER_ADDR 和 MASTER_PORT，防止 PyCharm 运行时报错
    # os.environ.setdefault('MASTER_ADDR', 'localhost')
    # os.environ.setdefault('MASTER_PORT', '12355')
    # # # 初始化分布式进程组
    # # # dist.init_process_group(backend='nccl', rank=rank, world_size=world_size)
    # # dist.init_process_group(backend='gloo', rank=0, world_size=world_size, init_method='tcp://127.0.0.1:12342')

    # 设置参数
    world_size = 1  # 根据实际情况调整
    host_name = 'localhost' #  主机名
    port = 12345 # 端口号
    rank = 0
    # 创建TCPStore并禁用libuv
    store = dist.TCPStore(
        host_name,
        port,
        world_size,
        rank == 0,  # is_master参数，rank 0为主节点
        timeout=datetime.timedelta(seconds=30),
        use_libuv=False  # 关键：禁用libuv
    )
    # 初始化进程组
    dist.init_process_group(
        backend='gloo',
        rank=rank,
        world_size=world_size,
        store=store
    )

    # 设置同步屏障，确保所有进程在此同步
    dist.barrier()

    # 从配置文件中读取随机数种子，并设置全局随机数种子
    seed = config.SEED
    torch.manual_seed(seed)  # 设置 PyTorch 的随机数种子
    np.random.seed(seed)  # 设置 NumPy 的随机数种子

    # 启用 cuDNN 的 benchmark 模式，加速卷积操作
    cudnn.benchmark = True

    # 创建输出目录，如果目录不存在则创建
    os.makedirs(config.OUTPUT, exist_ok=True)

    # 创建日志记录器，记录输出日志
    logger = create_logger(
        output_dir=config.OUTPUT,  # 日志输出目录
        # dist_rank=dist.get_rank(),  # 当前进程的 rank
        # name=f"{config.MODEL.NAME}",  # 日志的名称
        file=args.file  # 日志文件名
    )
    args.logger = logger  # 将日志记录器添加到 args 中

    # 如果当前进程为主进程（rank 为 0），保存配置文件到输出目录
    if dist.get_rank() == 0:
        path = os.path.join(config.OUTPUT, "config_{}.yaml".format(args.file))  # 配置文件路径
        with open(path, "w") as f:
            f.write(config.dump())  # 将配置内容写入文件
        logger.info(f"Full config saved to {path}")  # 记录日志，提示配置文件已保存

    # 打印配置内容到日志中
    logger.info(config.dump())

    # 调用主程序，开始执行主要逻辑
    main(config, args)
































