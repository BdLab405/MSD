# 导入必要的库
import torch  # PyTorch深度学习框架
import torch.nn as nn  # PyTorch神经网络模块
from torchvision import models  # torchvision预训练模型
import numpy as np  # 数值计算库
import math  # 数学函数
import torch.nn.functional as F  # PyTorch函数操作
import torch.nn.utils.weight_norm as weightNorm  # 权重归一化

# 定义ResNet模型字典，映射模型名称到对应的torchvision模型函数
resnet_dict = {
    "ResNet18": models.resnet18,
    "ResNet34": models.resnet34,
    "ResNet50": models.resnet50,
    "ResNet101": models.resnet101,
    "ResNet152": models.resnet152
}

# 计算特征的可区分性权重
def compute_discriminability(features, logits, k=20):

    """动态调整k值的可区分性计算"""
    features = F.normalize(features, dim=1)
    B = features.size(0)

    # 动态调整k值不超过批次大小
    k = min(k, B - 1)  # 因为包括自身，最多取B-1个近邻

    probs = F.softmax(logits, dim=1)
    entropy = -torch.sum(probs * torch.log(probs + 1e-8), dim=1)

    similarity = torch.mm(features, features.t())
    _, idx = torch.topk(similarity, k=k + 1, dim=1)  # +1包含自身

    # 移除自身索引（如果k需要排除自身）
    idx = idx[:, 1:]  # 移除第一个元素（自身）

    near_entropy = entropy[idx]
    hu_sample = torch.mean(near_entropy, dim=1)

    near_similarity = similarity.gather(1, idx)
    hd_sample = torch.mean(near_similarity, dim=1)

    discriminability = hd_sample / (hu_sample + 1e-8)
    discriminability = discriminability / discriminability.sum(dim=0, keepdim=True)
    return discriminability

# BiATEN模型类，用于多源域适应
class BiATEN(nn.Module):
    def __init__(self, args, config, kwargs) -> None:
        super().__init__()
        self.config = config  # 模型配置
        self.hidden_dim = config.MODEL.ATTN.HIDDEN_DIM  # 注意力隐藏层维度
        self.num_classes = args.class_num  # 类别数量
        self.args = args  # 训练参数
        self.heads = config.MODEL.ATTN.HEADS  # 注意力头数
        self.feature_dim = config.MODEL.ATTN.FEATURE_DIM  # 特征维度
        self.source_backbones = [0] * len(args.source_list)  # 源模型backbone列表
        self.source_clfs = [0] * len(args.source_list)  # 源模型分类器列表
        self.source_bottlenecks = [0] * len(args.source_list)  # 源模型瓶颈层列表
        self.model_count = len(args.source_list)  # 使用实际源域数量
        self.attn_method = config.MODEL.DIS  # 注意力方法
        self.attn = BiAttn(fea_dim=256, sem_dim=args.class_num, hid_dim=self.hidden_dim, domain_num=self.model_count,
                           n_head=self.heads)  # 双向注意力层
        
        # 初始化源模型的backbone、分类器和瓶颈层
        for i in args.source_list:
            backbone = kwargs['model_type']['backbone']
            backbone_param = kwargs['model_param']['backbone']
            clf = kwargs['model_type']['clf']
            clf_param = kwargs['model_param']['clf']
            bottleneck = kwargs['model_type']['bottleneck']
            bottleneck_param = kwargs['model_param']['bottleneck']
            self.source_backbones[args.domain2idx[i]] = backbone(**backbone_param)
            self.source_clfs[args.domain2idx[i]] = clf(**clf_param)
            self.source_bottlenecks[args.domain2idx[i]] = bottleneck(**bottleneck_param)

        # 加载预训练模型参数
        backbone_init_func = kwargs['model_load']['backbone']
        clf_init_func = kwargs['model_load']['clf']
        bottleneck_init_func = kwargs['model_load']['bottleneck']
        for i in range(len(self.source_backbones)):
            if self.source_backbones[i] != 0:
                model_path = args.model_path[args.idx2domain[i]]
                backbone_init_func(self.source_backbones[i], model_path)
                clf_init_func(self.source_clfs[i], model_path)
                bottleneck_init_func(self.source_bottlenecks[i], model_path)

        # 将模型列表转换为ModuleList
        self.source_backbones = nn.ModuleList(self.source_backbones)
        self.source_clfs = nn.ModuleList(self.source_clfs)
        self.source_bottlenecks = nn.ModuleList(self.source_bottlenecks)
        # 代理可区分性感知模块参数
        self.k_neighbors = 20  # 近邻数量

    # 跨域特征分类
    def cross_fc(self, fea):
        assert fea.shape[1] == 256  # 检查特征维度
        outputs = []
        for i in range(self.model_count):  # 遍历所有源模型
            net = self.source_clfs[i]  # 获取当前源模型的分类器
            cur = net(fea)  # 分类预测
            outputs.append(cur)
        allout = torch.stack(outputs, 1)  # 堆叠所有输出
        return allout.float()  # 返回浮点结果

    # 提取backbone特征
    def backbone(self, x):
        all_features = []
        for j in range(self.model_count):  # 遍历所有源模型
            fea = self.source_backbones[j].forward_features(x)  # 提取特征
            all_features.append(fea)
        all_features = torch.stack(all_features, 1)  # B, 5, 1024
        return all_features.float()

    # 特征瓶颈层
    def bottleneck(self, fea):
        all_bot = []
        for j in range(self.model_count):  # 遍历所有源模型
            cur = fea[:, j, :]  # 当前源模型特征
            bot_fea = self.source_bottlenecks[j](cur)  # 通过瓶颈层
            all_bot.append(bot_fea)
        all_bot = torch.stack(all_bot, 1)  # 堆叠所有瓶颈特征
        return all_bot.float()

    # 分类器
    def fc(self, x):
        allout = []
        for i in range(self.model_count):  # 遍历所有源模型
            cur = x[:, i, :]  # 当前源模型特征
            net = self.source_clfs[i]  # 获取分类器
            cur = net(cur)  # 分类预测
            allout.append(cur)
        allout = torch.stack(allout, 1)  # 堆叠所有输出
        return allout.float()

    # 前向传播
    def forward(self, x, use_attn, cluster_fea=None, all_centroid=None):
        # 通过瓶颈层获取特征
        bot_fea = self.bottleneck(x)  # B,5,256
        cross_output_all = []
        
        # 计算跨域分类输出
        for j in range(self.model_count):
            cur_bot_fea = bot_fea[:, j, :]  # 当前源模型特征
            cross_output = self.cross_fc(cur_bot_fea)  # 跨域分类
            cross_output_all.append(cross_output)
        cross_output_all = torch.stack(cross_output_all, 1)  # B,5,5,345
        
        # 计算注意力权重和语义损失
        self.origin_sem, self.ens_sem, self.wei, self.sem_loss = self.attn(bot_fea, cross_output_all)

        # 计算每个源模型的代理可区分性权重
        discriminability_weights = []
        for j in range(self.model_count):
            # 提取第j个源模型的特征和预测结果
            domain_features = bot_fea[:, j, :]  # B, 256
            domain_logits = self.fc(bot_fea)[:, j, :]  # B, num_classes

            # 计算该源模型的可区分性权重
            domain_discriminability = compute_discriminability(
                domain_features,
                domain_logits,
                k=self.k_neighbors
            )
            discriminability_weights.append(domain_discriminability)

        # 将每个样本的可区分性权重堆叠为张量 (B, model_count)
        discriminability_weights = torch.stack(discriminability_weights, dim=1)#1
        # 将代理可区分性权重与 self.wei 相乘
        self.wei = (self.wei + discriminability_weights) / 2

        # 根据是否使用注意力选择输出
        origin_pred = self.origin_sem if not use_attn else self.ens_sem
        if not self.training:  # 非训练模式直接返回
            return bot_fea, origin_pred, self.wei
        else:  # 训练模式计算损失
            assert (cluster_fea is not None) and (all_centroid is not None)
            wei = self.wei  # 注意力权重
            out = torch.einsum('BNC, BN -> BC', origin_pred, wei)  # 加权预测
            mix_feas = torch.einsum('BNL, BN -> BL', cluster_fea, wei)  # 混合特征
            initc = torch.einsum('CNL, BN -> BCL', all_centroid, wei)  # 初始中心
            
            # 计算预测结果
            pred = []
            for i in range(mix_feas.shape[0]):
                val, dd = torch.cdist(mix_feas[i].unsqueeze(0), initc[i]).min(-1)
                pred.append(dd.long())
            pred = torch.tensor(pred).long().cuda()
            
            # 计算交叉熵损失和熵损失
            cross_ent = self.args.alpha * nn.CrossEntropyLoss(label_smoothing=0.1)(out, pred)
            imloss = ent_loss(out)
            loss = cross_ent * self.args.alpha + self.sem_loss * self.args.beta + imloss
            return loss, pred

# 计算注意力分数
def compute_attn(q_emb, k_emb, dis='cosine'):
    assert q_emb.shape[-1] == k_emb.shape[-1]  # 检查维度匹配
    B, N, L = k_emb.shape  # 获取形状信息
    if dis == "cosine":  # 余弦相似度
        raw_score = F.cosine_similarity(q_emb.view(B, 1, -1), k_emb, dim=-1)
    elif dis == "dotproduct":  # 点积相似度
        raw_score = torch.sum(q_emb.view(B, 1, -1) * k_emb, dim=-1) / (math.sqrt(L))
    else:
        raise ValueError('invalid att type: {}'.format(dis))
    score = raw_score.softmax(1)  # softmax归一化
    return score

# 单头注意力机制
class Head(nn.Module):
    def __init__(self, key_dim, query_dim, hid_dim, temp=1, att="cosine"):
        super(Head, self).__init__()
        self.linear_q = nn.Linear(query_dim, hid_dim)  # 查询线性变换
        self.linear_k = nn.Linear(key_dim, hid_dim)  # 键线性变换
        self.temp = temp  # 温度参数
        self.att = att  # 注意力类型
        for m in self.modules():  # 初始化权重
            if isinstance(m, nn.Linear):
                m.weight.data.normal_(0, 0.01)

    def forward(self, cat_proto):
        n_class, n_extractors, fea_dim = cat_proto.shape  # 获取输入形状
        q = cat_proto.reshape(n_class, -1)  # 重塑查询
        k = cat_proto  # 键
        q_emb = self.linear_q(q)  # 查询嵌入
        k_emb = self.linear_k(k)  # 键嵌入
        
        # 计算注意力分数
        if self.att == "cosine":
            raw_score = F.cosine_similarity(q_emb.view(n_class, 1, -1), k_emb.view(n_class, n_extractors, -1), dim=-1)
        elif self.att == "dotproduct":
            raw_score = torch.sum(q_emb.view(n_class, 1, -1) * k_emb.view(n_class, n_extractors, -1), dim=-1) / (
                math.sqrt(fea_dim))
        else:
            raise ValueError('invalid att type: {}'.format(self.att))
        score = F.softmax(self.temp * raw_score, dim=1)  # softmax归一化
        return score

# 语义头
class SemHead(nn.Module):
    def __init__(self, key_dim, query_dim, hid_dim, temp=1, att="cosine"):
        super(SemHead, self).__init__()
        self.linear_q = nn.Linear(query_dim, hid_dim)  # 查询线性变换
        self.linear_k = nn.Linear(key_dim, hid_dim)  # 键线性变换
        self.temp = temp  # 温度参数
        self.att = att  # 注意力类型
        for m in self.modules():  # 初始化权重
            if isinstance(m, nn.Linear):
                m.weight.data.normal_(0, 0.005)

    def forward(self, fea, sem):
        q_emb = self.linear_q(fea)  # 查询嵌入
        k_emb = self.linear_k(sem)  # 键嵌入
        score = compute_attn(q_emb, k_emb, dis=self.att)  # 计算注意力分数
        return score, q_emb

# 语义块
class SemBlock(nn.Module):
    def __init__(self, fea_dim, sem_dim, hid_dim, att="cosine", n_head=4) -> None:
        super().__init__()
        self.dis = att  # 注意力类型
        layers = []
        for i in range(n_head):  # 创建多头注意力
            layer = SemHead(sem_dim, fea_dim, hid_dim, att=att)
            layers.append(layer)
        self.layers = nn.ModuleList(layers)  # 多头注意力列表

    def forward(self, fea, sem, d):
        fea_deta = fea.detach()  # 分离特征梯度
        sem_deta = sem.detach()  # 分离语义梯度
        attns, feas = [], []
        for i in self.layers:  # 遍历所有注意力头
            attn, fea_emb = i(fea_deta, sem_deta)  # 计算注意力
            attns.append(attn)
            feas.append(fea_emb)
        attns = torch.stack(attns, -1).mean(-1)  # 平均多头注意力
        feas = torch.stack(feas, 1)  # 堆叠特征嵌入
        ens_sem = torch.einsum('BNC, BN -> BC', sem_deta, attns)  # 增强语义
        return attns, feas, ens_sem

# 双向注意力机制
class BiAttn(nn.Module):
    def __init__(self, fea_dim, sem_dim, hid_dim, domain_num, sem_att="cosine", fea_att="cosine", n_head=4):
        super(BiAttn, self).__init__()
        self.domain_num = domain_num  # 域数量
        self.n_head = n_head  # 注意力头数
        self.fea_att = fea_att  # 特征注意力类型
        sem_lis, fea_as_q_lis = [], []
        
        # 创建语义块
        for _ in range(domain_num):
            layer = SemBlock(fea_dim, sem_dim, hid_dim, sem_att, n_head)
            sem_lis.append(layer)
        
        # 创建特征查询转换
        for _ in range(n_head):
            fea_as_q = nn.Linear(fea_dim * domain_num, hid_dim)
            fea_as_q_lis.append(fea_as_q)
        
        self.sem_blocks = nn.ModuleList(sem_lis)  # 语义块列表
        self.fea_as_q_lis = nn.ModuleList(fea_as_q_lis)  # 特征查询列表

    def forward(self, domain_fea, domain_sem):
        fea_embs, ens_sems, origin_sems = [], [], []
        sem_loss = 0  # 初始化语义损失
        
        # 处理每个域的特征和语义
        for d in range(self.domain_num):
            fea = domain_fea[:, d, :]  # B, 256
            sem = domain_sem[:, d, :, :]  # B, 5, 345
            net = self.sem_blocks[d]  # 获取当前语义块
            sem_attn, fea_emb, ens_sem = net(fea, sem, d)  # 计算注意力

            fea_embs.append(fea_emb)
            ens_sems.append(ens_sem)
            origin_sems.append(sem[:, d, :])
            sem_loss += ent_loss(ens_sem)  # 计算熵损失
            sem_loss += ent_loss(sem[:, d, :])  # 累加语义损失
        
        ens_sems = torch.stack(ens_sems, 1)  # B, 5, 345
        origin_sems = torch.stack(origin_sems, 1)  # B, 5, 345
        fea_keys = torch.stack(fea_embs, 1)  # B, 5, n_head, hid

        # 计算特征注意力
        fea_q_in = domain_fea.detach().reshape(domain_fea.shape[0], -1)
        fea_qs = []
        for i in self.fea_as_q_lis:
            fea_emb = i(fea_q_in)
            fea_qs.append(fea_emb)
        fea_qs = torch.stack(fea_qs, 1)  # B, n_head, hid
        
        # 计算查询注意力
        q_attns = []
        for i in range(self.n_head):
            fea_key = fea_keys[:, :, i, :]  # B, 5, hid
            fea_q = fea_qs[:, i, :]  # B, hid
            attn = compute_attn(fea_q, fea_key, dis=self.fea_att)  # 计算注意力
            q_attns.append(attn)
        q_attns = torch.stack(q_attns, -1).mean(-1)  # B, 5
        
        return origin_sems, ens_sems, q_attns, sem_loss  # 返回结果

# 计算熵
def entropy(input):
    epsilon = 1e-5  # 小常数防止log(0)
    entropy = -input * torch.log(input + epsilon)  # 熵计算
    entropy = torch.sum(entropy, dim=1)  # 沿类别维度求和
    return entropy.mean()  # 返回平均熵

# 计算广义熵
def gentropy(softmax_out):
    epsilon = 1e-5  # 小常数防止log(0)
    msoftmax = softmax_out.mean(dim=0)  # 平均softmax输出
    gentropy = -msoftmax * torch.log(msoftmax + epsilon)  # 广义熵计算
    return torch.sum(gentropy)  # 返回总和

# 计算熵损失
def ent_loss(out):
    softmax_out = nn.Softmax(dim=1)(out)  # softmax归一化
    entropy_loss = entropy(softmax_out) - gentropy(softmax_out)  # 熵损失
    return entropy_loss

# 权重初始化
def init_weights(m):
    classname = m.__class__.__name__  # 获取类名
    if classname.find('Conv2d') != -1 or classname.find('ConvTranspose2d') != -1:  # 卷积层
        nn.init.kaiming_uniform_(m.weight)  # Kaiming初始化
        nn.init.zeros_(m.bias)  # 偏置置零
    elif classname.find('BatchNorm') != -1:  # 批归一化层
        nn.init.normal_(m.weight, 1.0, 0.02)  # 正态初始化
        nn.init.zeros_(m.bias)  # 偏置置零
    elif classname.find('Linear') != -1:  # 线性层
        nn.init.xavier_normal_(m.weight)  # Xavier初始化
        nn.init.zeros_(m.bias)  # 偏置置零

# 特征瓶颈层
class feat_bottleneck(nn.Module):
    def __init__(self, feature_dim, bottleneck_dim=256, type="bn"):
        super(feat_bottleneck, self).__init__()
        self.bn = nn.BatchNorm1d(bottleneck_dim, affine=True)  # 批归一化
        self.relu = nn.ReLU(inplace=True)  # ReLU激活
        self.dropout = nn.Dropout(p=0.5)  # Dropout层
        self.bottleneck = nn.Linear(feature_dim, bottleneck_dim)  # 线性瓶颈层
        self.bottleneck.apply(init_weights)  # 初始化权重
        self.type = type  # 类型标识

    def forward(self, x):
        x = self.bottleneck(x)  # 线性变换
        if self.type == "bn":  # 如果需要批归一化
            x = self.bn(x)  # 批归一化
        return x  # 返回瓶颈特征

# 特征分类器
class feat_classifier(nn.Module):
    def __init__(self, class_num, bottleneck_dim=256, type="wn"):
        super(feat_classifier, self).__init__()
        self.type = type  # 类型标识
        if type == 'wn':  # 权重归一化
            self.fc = weightNorm(nn.Linear(bottleneck_dim, class_num), name="weight")  # 权重归一化线性层
            self.fc.apply(init_weights)  # 初始化权重
        else:  # 普通线性层
            self.fc = nn.Linear(bottleneck_dim, class_num)
            self.fc.apply(init_weights)

    def forward(self, x):
        x = self.fc(x)  # 线性变换
        return x  # 返回分类结果

# 源模型
class sourcemodel(nn.Module):
    def __init__(self, kwargs):
        super().__init__()
        # 从参数中获取模型组件
        backbone = kwargs['model_type']['backbone']
        backbone_param = kwargs['model_param']['backbone']
        clf = kwargs['model_type']['clf']
        clf_param = kwargs['model_param']['clf']
        bottleneck = kwargs['model_type']['bottleneck']
        bottleneck_param = kwargs['model_param']['bottleneck']

        # 初始化模型组件
        self.source_backbone = backbone(**backbone_param)  # backbone网络
        self.source_clf = clf(**clf_param)  # 分类器
        self.source_bottleneck = bottleneck(**bottleneck_param)  # 瓶颈层

    def forward(self, x, y):
        # 修改这里，调用forward_features方法并处理返回值
        feature = self.source_backbone.forward_features(x)  # 现在返回的是单一特征张量
        output = self.source_bottleneck(feature)  # 通过瓶颈层
        pred = self.source_clf(output)  # 分类预测

        loss = nn.CrossEntropyLoss(label_smoothing=0.1)(pred, y)  # 计算交叉熵损失

        return loss, pred  # 返回损失和预测


class Res50(nn.Module):
    def __init__(self):
        super(Res50, self).__init__()
        model_resnet = models.resnet50(pretrained=True)
        self.conv1 = model_resnet.conv1
        self.bn1 = model_resnet.bn1
        self.relu = model_resnet.relu
        self.maxpool = model_resnet.maxpool
        self.layer1 = model_resnet.layer1
        self.layer2 = model_resnet.layer2
        self.layer3 = model_resnet.layer3
        self.layer4 = model_resnet.layer4
        self.avgpool = model_resnet.avgpool
        self.in_features = model_resnet.fc.in_features
        self.fc = model_resnet.fc

    # 定义forward_features方法，只返回特征张量
    def forward_features(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        return x  # 只返回特征张量，不返回元组