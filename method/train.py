"""VT-FSL meta-tuning.

Fixes relative to the released script:
  * validation used the TRAINING synthetic cache (it was loaded, then overwritten), so
    the k selected on validation was meaningless (upstream issue #6) -> each split now
    has its own third-view source;
  * --resume loaded checkpoint['model'] but checkpoints store 'state_dict';
  * dataset root was hard-coded to /dataset -> --data-root; any dataset name works;
  * --train-way can differ from the evaluation --way (e.g. 3-way base, 2-way val/test);
  * 15 queries were hard-coded in places -> --query everywhere;
  * --backbone visformer-t (as in the README) is accepted; --init points to the
    pre-trained backbone; num_workers is unrestricted (0 works on Windows).
New: --third-view {synthetic, none, dir} selects the third vertex of the volume alignment
(see data/third_view.py). 'none' is the 2-vector baseline.
"""
import argparse
import os
import sys

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('--seed', type=int, default=12345)
parser.add_argument('--name', type=str, default='')
parser.add_argument('--shot', type=int, default=5)
parser.add_argument('--way', type=int, default=5, help='ways for validation episodes')
parser.add_argument('--train-way', type=int, default=None, help='ways for training episodes (default: --way)')
parser.add_argument('--query', type=int, default=15)
parser.add_argument('--dataset', type=str, default='CIFAR-FS')
parser.add_argument('--image_size', type=int, default=224)
parser.add_argument('--episode', type=int, default=600, help='validation episodes per epoch')
parser.add_argument('--feat-size', type=int, default=384)
parser.add_argument('--semantic-size', type=int, default=512)
parser.add_argument('--backbone', type=str, default='visformer')
parser.add_argument('--lr', type=float, default=5e-4)
parser.add_argument('--lr1', type=float, default=1e-6)
parser.add_argument('--init', type=str, default=None,
                    help='pre-trained backbone (default ./checkpoint/visformer-<dataset>.pth)')
parser.add_argument('--resume', type=str, default='')
parser.add_argument('--overwrite', action='store_true', help='reuse an existing save folder')
parser.add_argument('--epoch', type=int, default=100)
parser.add_argument('--stage', type=float, default=3)
parser.add_argument('--num_workers', type=int, default=8)
parser.add_argument('--t', type=float, default=0.2)
parser.add_argument('--gpu', default='0')
import fsl_common  # noqa: E402  (method/ is on sys.path when run as a script)
fsl_common.add_common_args(parser)
args = parser.parse_args()
os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402
from torch.utils.tensorboard import SummaryWriter  # noqa: E402
from timm.optim import AdamW  # noqa: E402

import utils  # noqa: E402
from data.dataloader import EpisodeSampler  # noqa: E402
from data.third_view import IndexedDataset, ThirdViewSource  # noqa: E402


def kernel_fn(x, y, type='rbf', sigma=1.0, degree=3, coef0=1.0):
    if type == 'linear':
        return x @ y.T
    elif type == 'poly':
        return (x @ y.T + coef0) ** degree
    elif type == 'rbf':
        x_norm = (x ** 2).sum(dim=1, keepdim=True)  # (B1, 1)
        y_norm = (y ** 2).sum(dim=1, keepdim=True)  # (B2, 1)
        dist = x_norm - 2 * x @ y.T + y_norm.T      # (B1, B2)
        return torch.exp(-dist / (2 * sigma ** 2))
    else:
        raise ValueError(f"Unknown kernel type: {type}")


def volume_computation_with_kernel(anchor, *inputs, kernel_type='rbf', sigma=1.0, degree=3, coef0=1.0):
    """Volume of the parallelotope spanned by (anchor_i, input1_j, input2_j, ...) in the
    kernel-induced feature space, for all pairs (i, j). anchor: (B1, D); inputs: (B2, D).
    With a single input this is the 2-vector case (a monotone function of distance)."""
    batch_size1 = anchor.shape[0]
    batch_size2 = inputs[0].shape[0]

    aa = kernel_fn(anchor, anchor, type=kernel_type, sigma=sigma, degree=degree, coef0=coef0)
    aa_diag = torch.diagonal(aa, dim1=0, dim2=1).unsqueeze(1).expand(-1, batch_size2)
    l_inputs = [kernel_fn(anchor, input, type=kernel_type, sigma=sigma, degree=degree, coef0=coef0)
                for input in inputs]
    input_dot_products = []
    for input1 in inputs:
        row = []
        for input2 in inputs:
            dot = kernel_fn(input1, input2, type=kernel_type, sigma=sigma, degree=degree, coef0=coef0)
            row.append(torch.diagonal(dot, dim1=0, dim2=1).unsqueeze(0).expand(batch_size1, -1))
        input_dot_products.append(row)

    G = torch.stack(
        [torch.stack([aa_diag] + l_inputs, dim=-1)] +
        [torch.stack([l_inputs[i]] + input_dot_products[i], dim=-1) for i in range(len(inputs))],
        dim=-2)  # (B1, B2, n_modalities, n_modalities)
    gram_det = torch.det(G.float())
    return torch.sqrt(torch.clamp(gram_det, min=1e-8))


def main(args):
    fsl_common.check_args(args)
    utils.set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_way = args.train_way or args.way

    svname = args.name + '{}-shot'.format(args.shot)
    args.work_dir = os.path.join('./save', args.dataset, svname)
    if args.resume or args.overwrite:
        os.makedirs(args.work_dir, exist_ok=True)
    else:
        utils.ensure_path(args.work_dir)  # refuses to overwrite a previous run; use --name/--overwrite
    utils.set_log_path(args.work_dir)
    utils.log(vars(args))
    writer = SummaryWriter(os.path.join(args.work_dir, 'tensorboard'))

    # ── data ──────────────────────────────────────────────────────────────
    tf_train, tf_val = fsl_common.transforms_for(args.dataset)
    train_dataset = fsl_common.image_folder(args, 'base', tf_train)
    val_dataset = fsl_common.image_folder(args, 'val', tf_val)
    utils.log('train dataset: {} (x{}), {} classes, {}-way episodes'.format(
        train_dataset[0][0].shape, len(train_dataset), len(train_dataset.classes), train_way))
    utils.log('val dataset: {} (x{}), {} classes, {}-way episodes'.format(
        val_dataset[0][0].shape, len(val_dataset), len(val_dataset.classes), args.way))
    if len(train_dataset.classes) < train_way or len(val_dataset.classes) < args.way:
        raise ValueError(f"not enough classes for {train_way}-way training / {args.way}-way validation")

    per_ep = args.shot + args.query
    n_episodes = int(len(train_dataset) / (train_way * per_ep))
    train_loader = DataLoader(IndexedDataset(train_dataset),
                              batch_sampler=EpisodeSampler(train_dataset.targets, n_episodes, train_way,
                                                           per_ep, fix_seed=False),
                              num_workers=args.num_workers, pin_memory=True)
    val_loader = DataLoader(IndexedDataset(val_dataset),
                            batch_sampler=EpisodeSampler(val_dataset.targets, args.episode, args.way, per_ep),
                            num_workers=args.num_workers, pin_memory=True)

    # third vertex per split (the released code used the TRAIN cache for validation)
    third_train = ThirdViewSource(args.third_view, train_dataset, 'base', tf_train, True, args)
    third_val = ThirdViewSource(args.third_view, val_dataset, 'val', tf_val, False, args)

    names_train = fsl_common.class_names(args.dataset, train_dataset)
    names_val = fsl_common.class_names(args.dataset, val_dataset)
    semantic = fsl_common.load_semantic(args, names_train, names_val)

    # ── model ─────────────────────────────────────────────────────────────
    model = fsl_common.build_model(args, len(train_dataset.classes))
    if not args.resume:
        init = args.init or './checkpoint/visformer-{}.pth'.format(args.dataset)
        checkpoint = torch.load(init, map_location=device)
        missing, unexpected = model.load_state_dict(checkpoint['state_dict'], strict=False)
        utils.log(f'init from {init}: {len(missing)} missing keys (new text modules), '
                  f'{len(unexpected)} unexpected keys')
    model = model.to(device)
    utils.log('num params: {}'.format(utils.compute_n_params(model)))

    optim_ids = {id(p) for p in model.t2i.parameters()} | {id(p) for p in model.t2i2.parameters()} | \
                {id(model.log_tau)}
    optim_params = [p for p in model.parameters() if id(p) in optim_ids]
    other_params = [p for p in model.parameters() if id(p) not in optim_ids]
    optimizer = AdamW([{'params': optim_params, 'lr': args.lr, 'weight_decay': 1e-4},
                       {'params': other_params, 'lr': args.lr1}], weight_decay=1e-4)

    start_epoch = 1
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device)
        model.load_state_dict(checkpoint['state_dict'])  # was checkpoint['model'] (KeyError)
        optimizer.load_state_dict(checkpoint['optimizer'])
        start_epoch = checkpoint['epoch'] + 1
        utils.log(f'resumed from {args.resume} at epoch {checkpoint["epoch"]}')

    save_epoch = 25
    max_va = 0.
    timer_used, timer_epoch = utils.Timer(), utils.Timer()
    ks = np.arange(0, 101) * 0.01 if third_val.enabled else np.array([0.0])

    for epoch in range(start_epoch, args.epoch + 1):
        timer_epoch.s()
        aves = {k: utils.Averager() for k in ['tl', 'ta', 'va']}
        writer.add_scalar('lr', optimizer.param_groups[0]['lr'], epoch)

        # ── train ─────────────────────────────────────────────────────────
        model.train()
        labels = torch.arange(train_way).unsqueeze(-1).repeat(1, args.query).view(-1).to(device)
        for images, glabels, idx in train_loader:
            images, glabels = images.to(device), glabels.to(device)
            sup, que, sup_labels, sup_idx = fsl_common.split_episode(
                images, glabels, idx, train_way, args.shot, args.query)

            text = fsl_common.text_features(semantic, names_train, sup_labels, device)
            _, gen_support = model.fusion(sup, text, args)
            text_emb = F.normalize(model.t2i(text), dim=-1)
            gen_norm = F.normalize(gen_support, dim=-1)
            if third_train.enabled:
                third = third_train.support(sup_idx, train_way).to(device)
                _, third_feat = model(third)
                volume = volume_computation_with_kernel(text_emb, gen_norm, F.normalize(third_feat, dim=-1),
                                                        kernel_type='rbf', sigma=0.5)
            else:  # 2-vector baseline
                volume = volume_computation_with_kernel(text_emb, gen_norm, kernel_type='rbf', sigma=0.5)
            temp = model.log_tau.exp()
            targets = torch.arange(volume.shape[0], device=device)
            align_loss = (F.cross_entropy(-volume / temp, targets, label_smoothing=0.2) +
                          F.cross_entropy(-volume.T / temp, targets, label_smoothing=0.2)) / 2

            proto = gen_support.view(train_way, args.shot, -1).mean(dim=1)
            _, query = model(que)
            logits = F.normalize(query, dim=-1) @ F.normalize(proto, dim=-1).t()
            loss = F.cross_entropy(logits / args.t, labels) + align_loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            aves['tl'].add(loss.item())
            aves['ta'].add(utils.compute_acc(logits, labels))

        # ── validate (k for the combined prototype is selected HERE, on val only) ──
        model.eval()
        P_acc = {f'{k:.2f}': [] for k in ks}
        labels = torch.arange(args.way).unsqueeze(-1).repeat(1, args.query).view(-1).to(device)
        with torch.no_grad():
            for images, glabels, idx in val_loader:
                images, glabels = images.to(device), glabels.to(device)
                sup, que, sup_labels, sup_idx = fsl_common.split_episode(
                    images, glabels, idx, args.way, args.shot, args.query)
                text = fsl_common.text_features(semantic, names_val, sup_labels, device)
                third = third_val.support(sup_idx, args.way).to(device) if third_val.enabled else None
                gen_proto, sup_proto = fsl_common.prototypes(model, sup, text, third, args.way, args.shot, args)
                _, query = model(que)
                qn = F.normalize(query, dim=-1)
                aves['va'].add(utils.compute_acc(qn @ F.normalize(gen_proto, dim=-1).t(), labels))
                for k in ks:
                    proto = gen_proto if sup_proto is None else k * sup_proto + (1 - k) * gen_proto
                    P_acc[f'{k:.2f}'].append(utils.compute_acc(qn @ F.normalize(proto, dim=-1).t(), labels))

        for k, v in aves.items():
            aves[k] = v.item()
        best_k, best_k_acc = max(((k, utils.count_95acc(np.array(v))[0]) for k, v in P_acc.items()),
                                 key=lambda kv: kv[1])

        t_epoch = utils.time_str(timer_epoch.t())
        t_used = utils.time_str(timer_used.t())
        t_estimate = utils.time_str(timer_used.t() / (epoch - start_epoch + 1) * (args.epoch - start_epoch + 1))
        log_str = 'epoch {}, train {:.4f}|{:.2f}%, val {}-shot: {:.4f}, {:.4f} (k = {})'.format(
            epoch, aves['tl'], aves['ta'] * 100, args.shot, aves['va'], best_k_acc, best_k)
        writer.add_scalars('loss', {'train': aves['tl']}, epoch)
        writer.add_scalars('acc', {'train': aves['ta'], 'val': aves['va'], 'val_best_k': best_k_acc}, epoch)

        checkpoint = {'epoch': epoch, 'state_dict': model.state_dict(), 'optimizer': optimizer.state_dict(),
                      'k': float(best_k), 'third_view': args.third_view}
        if save_epoch and epoch % save_epoch == 0:
            torch.save(checkpoint, os.path.join(args.work_dir, 'epoch-{}.pth'.format(epoch)))
        epoch_best = max(aves['va'], best_k_acc)
        if epoch_best > max_va:
            max_va = epoch_best
            if aves['va'] >= best_k_acc:
                checkpoint['k'] = 0.0  # the text-fused prototype alone was best
            torch.save(checkpoint, os.path.join(args.work_dir, 'best.pth'))
        log_str += ' | MAX: {:.4f}, {} {}/{}'.format(max_va, t_epoch, t_used, t_estimate)
        utils.log(log_str)
        writer.flush()


if __name__ == '__main__':
    main(args)
