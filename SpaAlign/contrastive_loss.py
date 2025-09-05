import torch
import torch.nn as nn
import torch.nn.functional as F

def do_CL(X, Y, args):
    if args.normalize:
        X = F.normalize(X, dim=-1)
        Y = F.normalize(Y, dim=-1)
    criterion = nn.CrossEntropyLoss()
    B = X.size()[0]
    logits = torch.mm(X, Y.transpose(1, 0))  # B*B
    logits = torch.div(logits, args.T)
    labels = torch.arange(B).long().to(logits.device)  # B*1    
    CL_loss = criterion(logits, labels)

    return CL_loss

def cdist_loss(X, Y, args):
    dist = torch.cdist(X, Y, p=2)
    pos = torch.diag(dist)
    bs = X.size(0)
    mask = torch.eye(bs)
    if torch.cuda.is_available():
        device = X.device
        mask = mask.to(device)
    neg = (1 - mask) * dist + mask * args.margin
    neg = torch.relu(args.margin - neg) 
    loss = torch.mean(pos) + torch.sum(neg) / bs / (bs - 1)
    return loss
    

def calc_contrastive_loss(X, Y, args):
    CL_loss_1 = do_CL(X, Y, args)
    CL_loss_2 = do_CL(Y, X, args)
    CD_loss_1 = cdist_loss(X, Y, args)
    CD_loss_2 = cdist_loss(Y, X, args)
    # todo: Is there any trick for this
    res = 0.9 * (CL_loss_1 + CL_loss_2) / 2 + 0.1 * (CD_loss_1 + CD_loss_2) / 2
    return res
    # return CL_loss_1 + CL_loss_2



def dual_CL(X, Y, args):
    CL_loss_1, CL_acc_1 = do_CL(X, Y, args)
    CL_loss_2, CL_acc_2 = do_CL(Y, X, args)
    CD_loss_1 = cdist_loss(X, Y, args)
    CD_loss_2 = cdist_loss(Y, X, args)
    return (CL_loss_1 + CL_loss_2) / 2, (CL_acc_1 + CL_acc_2) / 2, (CD_loss_1 + CD_loss_2) / 2




def cl_with_mask(a, b, a2b, T, mask_diag=False):
    n_a2b = 1 - a2b
    a_f_num, b_f_num = a2b.size()
    if mask_diag:
        diag = torch.eye(a_f_num, b_f_num, device=a.device)
        n_diag = 1 - diag
    a2b_sim = torch.exp(a @ b.t() / T)
    a2b_n_sum = (a2b_sim * n_a2b).sum(dim=1, keepdims=True).repeat(1, b_f_num)
    a2b_loss = a2b_sim * a2b / (a2b_sim + a2b_n_sum)
    if mask_diag:
        a2b_loss *= n_diag
        denorm = (a2b - diag).sum(dim=1)
    else:
        denorm = a2b.sum(dim=1)
    a2b_loss = a2b_loss.sum(dim=1) / denorm
    log_a2b_loss = - torch.log(a2b_loss).mean()
    return log_a2b_loss

def cdist_with_mask(a, b, a2b, margin, mask_diag=False):
    dist = torch.cdist(a, b, p=2)
    pos_position = a2b
    if mask_diag:
        pos_position = pos_position - torch.eye(*a2b.shape, device=a2b.device)
    pos = dist[torch.where(pos_position == 1)]
    denorm = pos_position.sum()

    n_a2b = 1 - a2b
    neg = n_a2b * dist + a2b * margin
    neg = torch.relu(margin - neg)
    loss = pos.sum() / denorm + neg.sum() / n_a2b.sum()
    return loss
