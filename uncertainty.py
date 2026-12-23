# Uncertainty-aware speaker model for lab 3 (Li, Xiao, Lee, "Towards Robust
# Uncertainty-Aware Speaker Modeling", arXiv:2607.04937)

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

# mode -> (form of Lambda, form of the exponential factor); numbers are from the paper
MODES = {'aam':    (None,          None),            # control: no uncertainty in the loss
         'uaam1':  ('inter',       None),            # (1), previous U3-xi
         'uaam3':  ('inter_intra', None),            # (3)
         'uaam12': ('inter',       'inter'),         # (1)+(2)
         'uaam14': ('inter',       'inter_intra')}   # (1)+(4), the best in the paper


class XiPooling(nn.Module):
    # Gaussian posterior inference, eq. (2): frames with low precision get a low weight

    def __init__(self, dim, hidden=256, heads=4):
        super().__init__()
        self.prior   = nn.Parameter(torch.zeros(1, dim, 1))            # z_p
        self.fc1     = nn.Conv1d(dim, hidden, 1)
        self.bn1     = nn.BatchNorm1d(hidden)
        self.context = nn.TransformerEncoderLayer(hidden, heads, dim_feedforward=2*hidden,
                                                  dropout=0.0, batch_first=True)
        self.fc2     = nn.Linear(hidden, dim)

    def forward(self, x):                                              # x: (B, D, T)
        z = torch.cat((self.prior.expand(x.size(0), -1, -1), x), dim=2)
        h = self.bn1(F.relu(self.fc1(z))).transpose(1, 2)
        h = self.context(h)
        log_prec = 2*torch.log(F.softplus(self.fc2(h)) + 1e-6)         # (B, T+1, D)

        phi = (torch.softmax(log_prec, dim=1)*z.transpose(1, 2)).sum(dim=1)
        var = torch.exp(-torch.logsumexp(log_prec, dim=1))             # diagonal of L^-1

        return phi, var


class UncertaintyModel(nn.Module):
    # Lab 3 ResNet backbone + xi pooling + BN + linear layer; returns embedding and its variance

    def __init__(self, backbone, n_out=512, feat_dim=256*5):
        super().__init__()
        del backbone.attention, backbone.fc        # SP/ASP pooling and Maxout are replaced
        self.backbone = backbone
        self.pool     = XiPooling(feat_dim)
        self.bn       = nn.BatchNorm1d(feat_dim)
        self.fc       = nn.Linear(feat_dim, n_out)  # linear, so that eq. (4) holds

    def frame_features(self, wav):
        b = self.backbone
        with torch.no_grad():
            x = b.torchfb(wav) + 1e-6
            if b.log_input:
                x = x.log()
            x = b.instancenorm(x).unsqueeze(1)
        x = b.relu(b.bn1(b.conv1(x)))
        x = b.layer4(b.layer3(b.layer2(b.layer1(x))))
        return x.reshape(x.size(0), -1, x.size(-1))

    def forward(self, wav):
        phi, var = self.pool(self.frame_features(wav))

        # variance of BN: batch statistics in training, running statistics in evaluation
        bn_var = phi.detach().var(dim=0, unbiased=False) if self.training else self.bn.running_var

        emb = self.fc(self.bn(phi))                                          # eq. (3)
        cov = F.linear(var*self.bn.weight**2/(bn_var + self.bn.eps),
                       self.fc.weight**2)                                    # eq. (4), diagonal

        return emb, cov


class UncertaintyAAMSoftmax(nn.Module):
    # AAM-Softmax whose scale depends on the uncertainty and hardness of each sample

    def __init__(self, n_out, n_classes, mode='uaam14', margin=0.2, scale=32.0, lam=None, floor=0.1):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(n_classes, n_out))
        nn.init.xavier_normal_(self.weight)
        self.mode, self.margin, self.scale, self.floor = mode, margin, scale, floor
        # the smallest feasible lambda reported in the paper
        self.lam = lam if lam is not None else (1.2 if mode == 'uaam3' else 0.5)

    def uncertainty_scale(self, emb, cov, cosine, label):
        lambda_form, exp_form = MODES[self.mode]

        if lambda_form is None:
            return torch.ones_like(cosine[:, :1])

        target = cosine.gather(1, label.view(-1, 1))
        rival  = cosine.scatter(1, label.view(-1, 1), float('-inf')).max(dim=1, keepdim=True)[0]

        inter = target - rival                                          # eq. (9)
        intra = torch.exp(cosine.max(dim=1, keepdim=True)[0])           # eq. (12)
        terms = {'inter': inter, 'inter_intra': inter*intra}

        shift = self.lam - terms[lambda_form].detach()                  # eq. (8) / (11)

        # phi^T (Lambda + Sigma) phi / |phi|^2; the floor keeps it positive (not in the paper)
        unit  = F.normalize(emb, dim=1)
        denom = (unit**2*(shift + cov)).sum(dim=1, keepdim=True).clamp(min=self.floor)
        su    = denom.rsqrt()                                           # eq. (6)

        if exp_form is not None:
            su = torch.exp(terms[exp_form])*su                          # eq. (10) / (13)

        return su

    def forward(self, emb, cov, label):
        cosine = F.linear(F.normalize(emb), F.normalize(self.weight)).clamp(-1 + 1e-7, 1 - 1e-7)
        su     = self.uncertainty_scale(emb, cov, cosine, label)

        m    = self.margin
        sine = torch.sqrt(1 - cosine**2)
        phi  = cosine*math.cos(m) - sine*math.sin(m)
        phi  = torch.where(cosine > math.cos(math.pi - m), phi, cosine - math.sin(math.pi - m)*m)

        logits = self.scale*su*cosine.scatter(1, label.view(-1, 1), phi.gather(1, label.view(-1, 1)))

        loss = F.cross_entropy(logits, label)
        acc  = 100*(cosine.argmax(dim=1) == label).float().mean()

        return loss, acc, su.detach().mean()


def cosine_score(e, t):
    # eq. (16)
    return float((F.normalize(e, dim=0)*F.normalize(t, dim=0)).sum())


def uncertainty_cosine_score(e, t, cov_e, cov_t):
    # eq. (17) with diagonal covariances
    norm_e = (e**2/(1 + cov_e)).sum().sqrt()
    norm_t = (t**2/(1 + cov_t)).sum().sqrt()
    return float((e*t).sum()/(norm_e*norm_t))
