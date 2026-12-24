# The script is borrowed from the following repository: https://github.com/clovaai/voxceleb_trainer
# The script creates different loss functions


# Import of modules
import torch
import torch.nn as nn
import torch.nn.functional as F
import time, pdb, numpy, math


def accuracy(output, target, topk=(1, )):
    # Computes the precision@k for the specified values of k
    
    maxk = max(topk)
    batch_size = target.size(0)

    _, pred = output.topk(maxk, 1, True, True)
    pred = pred.t()
    correct = pred.eq(target.view(1, -1).expand_as(pred))

    res = []
    for k in topk:
        correct_k = correct[:k].view(-1).float().sum(0, keepdim=True)
        res.append(correct_k.mul_(100.0/batch_size))
    
    return res

class SoftmaxLoss(nn.Module):
    # Softmax loss

    def __init__(self, nOut, nClasses, **kwargs):
        super(SoftmaxLoss, self).__init__()

        self.test_normalize = True
        
        self.criterion  = torch.nn.CrossEntropyLoss()
        self.fc         = nn.Linear(nOut, nClasses)

        print('Initialised softmax loss.')

    def forward(self, x, label=None):

        x     = self.fc(x)
        nloss = self.criterion(x, label)
        prec1 = accuracy(x.detach(), label.detach(), topk=(1, ))[0]

        return nloss, prec1

class AMSoftmaxLoss(nn.Module):
    # Additive margin softmax loss

    def __init__(self, nOut, nClasses, margin=0.3, scale=15, **kwargs):
        super(AMSoftmaxLoss, self).__init__()

        self.test_normalize = True
        
        self.m = margin
        self.s = scale
        self.in_feats = nOut
        self.W = torch.nn.Parameter(torch.randn(nOut, nClasses), requires_grad=True)
        self.ce = nn.CrossEntropyLoss()
        
        nn.init.xavier_normal_(self.W, gain=1)

        print('Initialised AM softmax m=%.3f s=%.3f.'%(self.m,self.s))

    def forward(self, x, label=None):

        assert x.size()[0] == label.size()[0]
        assert x.size()[1] == self.in_feats

        x_norm = torch.norm(x, p=2, dim=1, keepdim=True).clamp(min=1e-12)
        x_norm = torch.div(x, x_norm)
        w_norm = torch.norm(self.W, p=2, dim=0, keepdim=True).clamp(min=1e-12)
        w_norm = torch.div(self.W, w_norm)
        costh = torch.mm(x_norm, w_norm)
        label_view = label.view(-1, 1)
        
        if label_view.is_cuda: label_view = label_view.cpu()
        
        delt_costh = torch.zeros(costh.size()).scatter_(1, label_view, self.m)
        
        if x.is_cuda: delt_costh = delt_costh.cuda()
        
        costh_m = costh - delt_costh
        costh_m_s = self.s*costh_m
        loss    = self.ce(costh_m_s, label)
        prec1   = accuracy(costh.detach(), label.detach(), topk=(1, ))[0]
        
        return loss, prec1

class AAMSoftmaxLoss(nn.Module):
    # Additive angular margin softmax loss

    def __init__(self, nOut, nClasses, margin=0.3, scale=15, easy_margin=False, **kwargs):
        super(AAMSoftmaxLoss, self).__init__()

        self.test_normalize = True
        
        self.m = margin
        self.s = scale
        self.in_feats = nOut
        self.weight = torch.nn.Parameter(torch.FloatTensor(nClasses, nOut), requires_grad=True)
        self.ce = nn.CrossEntropyLoss()
        
        nn.init.xavier_normal_(self.weight, gain=1)

        self.easy_margin = easy_margin
        self.cos_m = math.cos(self.m)
        self.sin_m = math.sin(self.m)

        # Make the function cos(theta+m) monotonic decreasing while theta in [0°, 180°]
        self.th = math.cos(math.pi - self.m)
        self.mm = math.sin(math.pi - self.m)*self.m

        print('Initialised AAM softmax margin %.3f scale %.3f.'%(self.m,self.s))

    def forward(self, x, label=None):

        assert x.size()[0] == label.size()[0]
        assert x.size()[1] == self.in_feats
        
        # cos(theta)
        cosine = F.linear(F.normalize(x), F.normalize(self.weight))
        
        # cos(theta + m)
        sine = torch.sqrt((1.0 - torch.mul(cosine, cosine)).clamp(0, 1))
        phi = cosine*self.cos_m - sine*self.sin_m

        if self.easy_margin:
            phi = torch.where(cosine > 0, phi, cosine)
        
        else:
            phi = torch.where((cosine - self.th) > 0, phi, cosine - self.mm)

        one_hot = torch.zeros_like(cosine)
        one_hot.scatter_(1, label.view(-1, 1), 1)
        output = (one_hot*phi) + ((1.0 - one_hot)*cosine)
        output = output*self.s

        loss   = self.ce(output, label)
        prec1  = accuracy(cosine.detach(), label.detach(), topk=(1, ))[0]
        
        return loss, prec1

class UAAMSoftmaxLoss(nn.Module):
    """
    Inter- and Intra-Speaker-Aware Uncertainty Softmax (формула 13 из статьи)
    
    su = exp(Λi · Λj) · ||φs|| / sqrt(φs^T (Λ + Σs) φs)
    
    где:
    - Λi = cos(θ_yi) - max_{j≠yi} cos(θ_j)  (inter-speaker hardness, формула 9)
    - Λj = exp(max_j cos(θ_j))  (intra-speaker confidence, формула 12)
    - Λ = (λ - (Λi · Λj).detach()) I  (формула 11), λ = 1.2
    """
    
    def __init__(self, nOut, nClasses, margin=0.2, scale=32, lambda_unc=1.2, **kwargs):
        super(UAAMSoftmaxLoss, self).__init__()
        
        self.test_normalize = True
        
        self.m = margin
        self.s = scale
        self.lambda_unc = lambda_unc  # λ из формулы 11
        self.in_feats = nOut
        self.weight = torch.nn.Parameter(torch.FloatTensor(nClasses, nOut), requires_grad=True)
        self.ce = nn.CrossEntropyLoss()
        
        nn.init.xavier_normal_(self.weight, gain=1)
        
        self.cos_m = math.cos(self.m)
        self.sin_m = math.sin(self.m)
        self.th = math.cos(math.pi - self.m)
        self.mm = math.sin(math.pi - self.m) * self.m
        
        print('Initialised UAAM softmax margin %.3f scale %.3f lambda_unc %.1f.' % 
              (self.m, self.s, self.lambda_unc))
    
    def forward(self, x, label=None, uncertainty=None):
        """
        x: embedding [batch_size, nOut]
        label: labels [batch_size]
        uncertainty: covariance Σs [batch_size, nOut] (diagonal)
        """
        assert x.size()[0] == label.size()[0]
        assert x.size()[1] == self.in_feats
        
        # Нормализация embedding
        x_norm = F.normalize(x, dim=1)
        w_norm = F.normalize(self.weight, dim=1)
        
        # Cosine similarities [batch_size, nClasses]
        cosine = torch.mm(x_norm, w_norm.t())
        
        # Inter-speaker hardness Λi (формула 9)
        # cos(θ_yi) - max_{j≠yi} cos(θ_j)
        batch_size = cosine.size(0)
        cos_yi = cosine.gather(1, label.view(-1, 1)).squeeze(1)  # [batch_size]
        
        # Маскируем target класс для поиска max среди non-target
        cosine_masked = cosine.clone()
        cosine_masked.scatter_(1, label.view(-1, 1), -999.0)
        max_cos_non_target = cosine_masked.max(dim=1)[0]  # [batch_size]
        
        Lambda_i = cos_yi - max_cos_non_target  # [batch_size]
        
        # Intra-speaker confidence Λj (формула 12)
        max_cos_all = cosine.max(dim=1)[0]  # [batch_size]
        Lambda_j = torch.exp(max_cos_all)  # [batch_size]
        
        # Bias term Λ (формула 11)
        Lambda_bias = (self.lambda_unc - (Lambda_i * Lambda_j).detach())  # [batch_size]
        
        # Uncertainty-aware scale factor su (формула 13)
        if uncertainty is not None:
            # φs^T (Λ + Σs) φs (поэлементно, так как диагональная ковариация)
            # Λ + Σs [batch_size, nOut]
            Lambda_plus_Sigma = Lambda_bias.unsqueeze(1) + uncertainty  # [batch_size, nOut]
            
            # φs^T (Λ + Σs) φs = sum(φs^2 * (Λ + Σs))
            phi_squared = x_norm ** 2  # [batch_size, nOut]
            phi_Lambda_Sigma_phi = (phi_squared * Lambda_plus_Sigma).sum(dim=1)  # [batch_size]
            
            # su = exp(Λi · Λj) · ||φs|| / sqrt(φs^T (Λ + Σs) φs)
            # ||φs|| = 1 после нормализации, но оставим для численной стабильности
            phi_norm = x_norm.norm(dim=1)  # [batch_size]
            
            su = torch.exp(Lambda_i * Lambda_j) * phi_norm / torch.sqrt(phi_Lambda_Sigma_phi.clamp(min=1e-12))
        else:
            # Если uncertainty не передан, используем обычный scale
            su = torch.ones(batch_size, device=x.device) * self.s
        
        # AAM-Softmax часть (формула 5)
        sine = torch.sqrt((1.0 - torch.mul(cosine, cosine)).clamp(0, 1))
        phi = cosine * self.cos_m - sine * self.sin_m
        phi = torch.where((cosine - self.th) > 0, phi, cosine - self.mm)
        
        one_hot = torch.zeros_like(cosine)
        one_hot.scatter_(1, label.view(-1, 1), 1)
        output = (one_hot * phi) + ((1.0 - one_hot) * cosine)
        
        # Применяем uncertainty-aware scale
        output = output * su.unsqueeze(1)
        
        loss = self.ce(output, label)
        prec1 = accuracy(cosine.detach(), label.detach(), topk=(1,))[0]
        
        return loss, prec1
