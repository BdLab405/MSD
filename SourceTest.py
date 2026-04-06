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
import argparse
import datetime
try:
    from apex import amp
except ImportError:
    amp = None
import warnings
import time
#warnings.filterwarnings('ignore')
def parse_test_args(target,source):
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--opts",
        help="Modify config options by adding 'KEY VALUE' pairs.",
        default=None,
        nargs='+',
    )
    #/home/std42/BI(2D)/dataset/PUtrainImage
    parser.add_argument('--cfg', type=str, default="configs/swin_ens.yaml", help='配置文件路径')
    parser.add_argument('--devices', type=int, default=0, help="device IDs")
    parser.add_argument('--data-root-path', type=str, default='/home/std42/BI(2D)/dataset/PUtrainImage', help='path to dataset txt files')
    parser.add_argument('--dataset', type=str, default='', help='数据集名称')
    parser.add_argument('--target', default=target)
    parser.add_argument('--source', default=source)#N15_M07_F10
    #N15_M07_F04 BTest Accuracy: 96.18%
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--num-classes', type=int, default=9)
    parser.add_argument('--output', default='my', type=str, metavar='PATH',help='root of output folder, the full path is <output>/<model_name>/<tag> (default: output)')
    parser.add_argument('--tag', help='tag of experiment')
    parser.add_argument('--alpha', type=float, default=.1, help='hyper-parameter alpha')
    parser.add_argument('--beta', type=float, default=.2, help='hyper-parameter beta')
    parser.add_argument('--log', default='log/', help='log path')
    parser.add_argument('--head_lr_ratio', type=float, default=3, help='hyper-parameter head learning rate ratio')
    parser.add_argument('--eval', action='store_true', help='perform evaluation only')
    parser.add_argument('--sourceOnly', action='store_true', default=False, help='perform source training only')
    parser.add_argument("--local_rank", nargs="+", type=int, help='local rank for DistributedDataParallel', default=0)
    parser.add_argument('--epochs', type=int, default=1)#1
    parser.add_argument('--class_num', default=9, type=int)
    parser.add_argument('--file', default='source_log', type=str)
    parser.add_argument('--lr', default=0, type=float)
    parser.add_argument('--decay1', default=0, type=float)
    parser.add_argument('--decay2', default=0, type=float)
    parser.add_argument('--sem_loss', default=0, type=float)
    parser.add_argument('--seed', default=996, type=int)
    parser.add_argument('--false', default=0, type=int)
    parser.add_argument('--tcp_port', default=12358, type=int)
    return parser.parse_args()
#本地改动，运行会自动上传
def load_model(args, config):
    # 初始化模型组件
    backbone = SwinTransformer(patch_size=4, window_size=7, embed_dim=128, depths=(2, 2, 18, 2), num_heads=(4, 8, 16, 32))
    bottleneck = feat_bottleneck(feature_dim=1024, bottleneck_dim=256)
    classifier = feat_classifier(class_num=args.num_classes)

    # 加载预训练权重
    model_dir = f"./source_model_weights/PUtrainImage"
    backbone.load_state_dict(torch.load(os.path.join(model_dir, f"{args.source}_backbone.pth")))
    bottleneck.load_state_dict(torch.load(os.path.join(model_dir, f"{args.source}_bottleneck.pth")))
    classifier.load_state_dict(torch.load(os.path.join(model_dir, f"{args.source}_clf.pth")))

    # 组合成完整模型
    model = nn.Sequential(
        backbone,
        bottleneck,
        classifier
    ).cuda()

    return model.eval()


def test(args, model, test_loader):
    correct = 0
    total = 0
    with torch.no_grad():
        for batch in test_loader:
            inputs, labels, _ = batch  # 正确解包三个元素
            inputs = inputs.cuda()
            labels = labels.cuda()
            outputs = model(inputs)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    accuracy = 100 * correct / total
    print(f"Test Accuracy: {accuracy:.2f}%")
    return accuracy
    # correct = 0
    # total = 0
    # with torch.no_grad():
    #     for i, batch in enumerate(test_loader):
    #
    #         # 检查 batch 是否为列表或元组
    #         if isinstance(batch, (list, tuple)):
    #             if len(batch) >= 2:  # 确保 batch 至少有两个元素
    #                 inputs = batch[0]
    #                 labels = batch[1]
    #
    #                 # 详细检查 inputs 的结构
    #                 if isinstance(inputs, (list, tuple)):
    #                     # 尝试从 inputs 元组中提取第一个 Tensor
    #                     tensor_found = False
    #                     for x in inputs:
    #                         if isinstance(x, torch.Tensor):
    #                             inputs = x
    #                             tensor_found = True
    #                             break
    #                     if not tensor_found:
    #                         continue
    #
    #                 # 检查 inputs 是否为 Tensor
    #                 if not isinstance(inputs, torch.Tensor):
    #                     continue
    #
    #                 # 将输入移至 GPU
    #                 inputs = inputs.cuda()
    #                 labels = labels.cuda()
    #
    #                 try:
    #                     # 尝试前向传播
    #                     outputs = model(inputs)
    #                 except Exception as e:
    #                     print(e)
    #                     continue
    #
    #                 # 计算准确率
    #                 _, predicted = torch.max(outputs.data, 1)
    #                 total += labels.size(0)
    #                 correct += (predicted == labels).sum().item()
    #             else:
    #                 print(f"Invalid batch length: {len(batch)}, skipping batch...")
    #         else:
    #             print(f"Invalid batch type: {type(batch)}, skipping batch...")

    accuracy = 100 * correct / total
    print(args.source, "-->", args.target, f"Test Accuracy: {accuracy:.2f}%")

def main():
    names = ['N09_M07_F10', 'N15_M01_F10', 'N15_M07_F04', 'N15_M07_F10']
    # names = ['N09_M07_F10', 'N15_M07_F04']
    port=0
    i = 1
    for source in names:
        for target in names:
            print(source,"-->",target)
            args = parse_test_args(target+".txt",source)
            config = get_config(args)
            import torch.multiprocessing as mp
            if config.AMP_OPT_LEVEL != "O0":
                assert amp is not None, "amp not installed!"
            if mp.get_start_method(allow_none=True) is None:
                mp.set_start_method('spawn')
            rank = int(os.environ.get('RANK', 0))
            num_gpus = torch.cuda.device_count()
            local_rank = int(os.environ.get('LOCAL_RANK', 0))
            torch.cuda.set_device(local_rank)
            world_size = 1
            host_name = '127.0.0.1'
            port = args.tcp_port + i
            rank = 0
            store = dist.TCPStore(
                host_name,
                port,
                world_size,
                rank == 0,  # is_master参数，rank 0为主节点
                timeout=datetime.timedelta(seconds=30),
                use_libuv=False  # 关键：禁用libuv
            )

            if not dist.is_initialized():
                dist.init_process_group(
                    backend='gloo',
                    rank=rank,
                    world_size=world_size,
                    store=store
                )
            dist.barrier()
            test_sets, test_loaders = build_test_loader(config, args)
            test_loader = test_loaders['test']
            model = load_model(args, config)
            test(args,model, test_loader)
            i +=1


if __name__ == "__main__":
    main()