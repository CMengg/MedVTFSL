"""VT-FSL evaluation on the novel classes.

Reports two accuracies with 95% confidence intervals:
  * text-fused prototype only,
  * combined prototype k * mean(real + third-view support) + (1 - k) * text-fused,
    where k comes from the checkpoint (selected on VALIDATION by train.py) unless --k
    is given. Never tune k on this script's output (that would select it on test data).
Third views are built from the episode's SUPPORT images only; queries never use them.
"""
import argparse
import os
import sys

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('--seed', type=int, default=12345)
parser.add_argument('--name', type=str, default='')
parser.add_argument('--shot', type=int, default=1)
parser.add_argument('--way', type=int, default=5)
parser.add_argument('--query', type=int, default=15)
parser.add_argument('--dataset', type=str, default='CIFAR-FS')
parser.add_argument('--image_size', type=int, default=224)
parser.add_argument('--episode', type=int, default=2000)
parser.add_argument('--feat-size', type=int, default=384)
parser.add_argument('--semantic-size', type=int, default=512)
parser.add_argument('--backbone', type=str, default='visformer')
parser.add_argument('--stage', type=float, default=3)
parser.add_argument('--num_workers', type=int, default=8)
parser.add_argument('--ckpt', type=str, default=None,
                    help='meta-tuned checkpoint (default checkpoint/<dataset>-<shot>-shot.pth)')
parser.add_argument('--k', type=float, default=None, help='override the validation-selected k')
parser.add_argument('--split', type=str, default='novel')
parser.add_argument('--aug_support', type=int, default=1, help=argparse.SUPPRESS)  # kept for old commands
parser.add_argument('--gpu', default='0')
import fsl_common  # noqa: E402
fsl_common.add_common_args(parser)
args = parser.parse_args()
os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402
from tqdm import tqdm  # noqa: E402

import utils  # noqa: E402
from data.dataloader import EpisodeSampler  # noqa: E402
from data.third_view import IndexedDataset, ThirdViewSource  # noqa: E402


def main(args):
    fsl_common.check_args(args)
    utils.set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.work_dir = os.path.join('./save', args.dataset, args.name + '{}-shot'.format(args.shot))
    os.makedirs(args.work_dir, exist_ok=True)
    utils.set_log_path(args.work_dir)

    _, tf_val = fsl_common.transforms_for(args.dataset)
    test_dataset = fsl_common.image_folder(args, args.split, tf_val)
    utils.log('fs dataset [{}]: {} (x{}), {} classes, {}-way {}-shot, third view: {}'.format(
        args.split, test_dataset[0][0].shape, len(test_dataset), len(test_dataset.classes),
        args.way, args.shot, args.third_view), 'test')
    sampler = EpisodeSampler(test_dataset.targets, args.episode, args.way, args.shot + args.query)
    loader = DataLoader(IndexedDataset(test_dataset), batch_sampler=sampler,
                        num_workers=args.num_workers, pin_memory=True)
    third = ThirdViewSource(args.third_view, test_dataset, args.split, tf_val, False, args)
    names = fsl_common.class_names(args.dataset, test_dataset)
    semantic = fsl_common.load_semantic(args, names)

    ckpt_path = args.ckpt or f'checkpoint/{args.dataset}-{args.shot}-shot.pth'
    checkpoint = torch.load(ckpt_path, map_location=device)
    # the classifier head size does not matter for few-shot evaluation
    n_head = checkpoint['state_dict'].get('head.weight', torch.empty(64, 1)).shape[0]
    model = fsl_common.build_model(args, n_head)
    model.load_state_dict(checkpoint['state_dict'], strict=False)
    model = model.to(device).eval()
    k = args.k if args.k is not None else float(checkpoint.get('k', 0.0))
    if not third.enabled:
        k = 0.0
    trained_with = checkpoint.get('third_view')
    if trained_with and trained_with != args.third_view:
        utils.log(f'WARNING: checkpoint was trained with --third-view {trained_with}, '
                  f'evaluating with {args.third_view}', 'test')
    utils.log(f'checkpoint {ckpt_path}, k = {k:.2f}', 'test')

    labels = torch.arange(args.way).unsqueeze(-1).repeat(1, args.query).view(-1).to(device)
    acc_gen, acc_comb = [], []
    with torch.no_grad():
        for images, glabels, idx in tqdm(loader, desc=f'fs-{args.shot}', leave=False):
            images, glabels = images.to(device), glabels.to(device)
            sup, que, sup_labels, sup_idx = fsl_common.split_episode(
                images, glabels, idx, args.way, args.shot, args.query)
            text = fsl_common.text_features(semantic, names, sup_labels, device)
            third_imgs = third.support(sup_idx, args.way).to(device) if third.enabled else None
            gen_proto, sup_proto = fsl_common.prototypes(model, sup, text, third_imgs, args.way, args.shot, args)
            _, query = model(que)
            qn = F.normalize(query, dim=-1)
            acc_gen.append(utils.compute_acc(qn @ F.normalize(gen_proto, dim=-1).t(), labels))
            proto = gen_proto if sup_proto is None else k * sup_proto + (1 - k) * gen_proto
            acc_comb.append(utils.compute_acc(qn @ F.normalize(proto, dim=-1).t(), labels))

    g, c = utils.count_95acc(np.array(acc_gen)), utils.count_95acc(np.array(acc_comb))
    utils.log('test [{}-way {}-shot, {} episodes, third view {}]: text-fused {:.2f} +- {:.2f} (%) | '
              'combined {:.2f} +- {:.2f} (%, k = {:.2f})'.format(
                  args.way, args.shot, args.episode, args.third_view,
                  g[0] * 100, g[1] * 100, c[0] * 100, c[1] * 100, k), 'test')


if __name__ == '__main__':
    main(args)
