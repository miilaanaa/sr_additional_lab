# Exercises in order to perform laboratory work


# Import of modules
import os
import random

import numpy

import torch
import torchaudio
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Parameter
from torch.utils.data import Dataset

from common import loadWAV, AugmentWAV
from ResNetBlocks import *
from preproc import PreEmphasis


class train_dataset_loader(Dataset):
    # Train dataset loader
    
    def __init__(self, train_list, max_frames, train_path, augment=False, musan_path=None, rir_path=None):

        self.max_frames  = max_frames
        self.augment     = augment

        if self.augment:
            self.augment_wav = AugmentWAV(musan_path=musan_path, rir_path=rir_path, max_frames=max_frames)

        # Make a dictionary of ID names and ID indices
        dictkeys = list(set([x.split()[0] for x in train_list]))
        dictkeys.sort()
        dictkeys = {key: ii for ii, key in enumerate(dictkeys)}

        # Parse the training list into file names and ID indices
        self.data_list  = []
        self.data_label = []
        
        for lidx, line in enumerate(train_list):
            data = line.strip().split()

            speaker_label = dictkeys[data[0]]
            filename = os.path.join(train_path, data[1])
            
            self.data_label.append(speaker_label)
            self.data_list.append(filename)

    def __getitem__(self, index):
        
        audio = loadWAV(self.data_list[index], self.max_frames, evalmode=False)

        if self.augment:
            ###########################################################
            # Here is your code: random choice of one distortion type
            # 0 - clean audio, 1 - reverberation, 2 - music, 3 - speech, 4 - noise

            augtype = random.randint(0, 4)

            if augtype == 1:
                audio = self.augment_wav.reverberate(audio)

            elif augtype == 2:
                audio = self.augment_wav.additive_noise('music', audio)

            elif augtype == 3:
                audio = self.augment_wav.additive_noise('speech', audio)

            elif augtype == 4:
                audio = self.augment_wav.additive_noise('noise', audio)

            ###########################################################
            
        return torch.FloatTensor(audio), self.data_label[index]

    def __len__(self):
        
        return len(self.data_list)
    
class test_dataset_loader(Dataset):
    # Test dataset loader
    
    def __init__(self, test_list, max_frames, test_path):

        self.max_frames  = max_frames

        # Make a dictionary of ID names and ID indices
        dictkeys = list(set([x.split()[0] for x in test_list]))
        dictkeys.sort()
        dictkeys = {key: ii for ii, key in enumerate(dictkeys)}

        # Parse the training list into file names and ID indices
        self.data_list  = []
        self.data_label = []
        
        for lidx, line in enumerate(test_list):
            data = line.strip().split()

            speaker_label = dictkeys[data[0]]
            filename = os.path.join(test_path, data[1])
            
            self.data_label.append(speaker_label)
            self.data_list.append(filename)

    def __getitem__(self, index):

        audio = loadWAV(self.data_list[index], self.max_frames, evalmode=True, num_eval=1)

        return torch.FloatTensor(audio), self.data_label[index]

    def __len__(self):
        
        return len(self.data_list)

class MaxoutLinear(nn.Module):
    # Maxout linear layer
    
    def __init__(self, *args, **kwargs):
        
        super(MaxoutLinear, self).__init__()

        self.linear1 = nn.Linear(*args, **kwargs)
        self.linear2 = nn.Linear(*args, **kwargs)

    def forward(self, x):
        
        return torch.max(self.linear1(x), self.linear2(x))

class ResNet(nn.Module):
    # ResNet model for speaker recognition with uncertainty estimation

    def __init__(self, block, layers, activation, num_filters, nOut, encoder_type='SP', n_mels=64, log_input=True, **kwargs):
        
        super(ResNet, self).__init__()

        print('Embedding size is %d, encoder %s.'%(nOut, encoder_type))

        self.inplanes     = num_filters[0]
        self.encoder_type = encoder_type
        self.n_mels       = n_mels
        self.log_input    = log_input

        self.torchfb        = torch.nn.Sequential(PreEmphasis(), 
                                                  torchaudio.transforms.MelSpectrogram(sample_rate=16000, 
                                                                                       n_fft=512, 
                                                                                       win_length=400, 
                                                                                       hop_length=160, 
                                                                                       window_fn=torch.hamming_window, 
                                                                                       n_mels=n_mels))
        self.instancenorm   = nn.InstanceNorm1d(n_mels)

        self.conv1  = nn.Conv2d(1, num_filters[0], kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1    = nn.BatchNorm2d(num_filters[0])
        self.relu   = activation(inplace=True)
        
        self.layer1 = self._make_layer(block, num_filters[0], layers[0], stride=1, activation=activation)
        self.layer2 = self._make_layer(block, num_filters[1], layers[1], stride=2, activation=activation)
        self.layer3 = self._make_layer(block, num_filters[2], layers[2], stride=2, activation=activation)
        self.layer4 = self._make_layer(block, num_filters[3], layers[3], stride=2, activation=activation)

        outmap_size = int(self.n_mels/8)

        self.attention = nn.Sequential(nn.Conv1d(num_filters[3]*outmap_size, 128, kernel_size=1), 
                                       nn.ReLU(), 
                                       nn.BatchNorm1d(128), 
                                       nn.Conv1d(128, num_filters[3]*outmap_size, kernel_size=1), 
                                       nn.Softmax(dim=2))
        
        if self.encoder_type == "SP":
            out_dim = num_filters[3]*outmap_size*2
        
        elif self.encoder_type == "ASP":
            out_dim = num_filters[3]*outmap_size*2
        
        else:
            raise ValueError('Undefined encoder')

        # Mean branch (original)
        self.fc_mean = nn.Sequential(MaxoutLinear(out_dim, nOut), nn.BatchNorm1d(nOut, affine=False))
        
        # Variance branch (new - for uncertainty estimation)
        self.fc_var = nn.Sequential(
            MaxoutLinear(out_dim, nOut),
            nn.Softplus()  # Ensures positive variance
        )

        for m in self.modules():

            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out')

            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def _make_layer(self, block, planes, blocks, stride=1, activation=nn.ReLU):

        downsample = None

        if stride != 1 or self.inplanes != planes*block.expansion:
            downsample = nn.Sequential(nn.Conv2d(self.inplanes, planes*block.expansion, kernel_size=1, stride=stride, bias=False), nn.BatchNorm2d(planes*block.expansion))

        layers = []
        layers.append(block(self.inplanes, planes, stride, downsample, activation=activation))
        self.inplanes = planes*block.expansion

        for _ in range(1, blocks):
            layers.append(block(self.inplanes, planes, activation=activation))

        return nn.Sequential(*layers)

    def new_parameter(self, *size):
        
        out = nn.Parameter(torch.FloatTensor(*size))
        nn.init.xavier_normal_(out)
        
        return out

    def forward(self, x):

        with torch.no_grad():
            
            with torch.cuda.amp.autocast(enabled=False):
                x = self.torchfb(x) + 1e-6
                
                if self.log_input: x = x.log()
                
                x = self.instancenorm(x).unsqueeze(1)

        # Frame level: convolutional backbone
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        # Merge channel and frequency axes, keep time axis: (N, C*F', T)
        x = x.reshape(x.size(0), -1, x.size(-1))

        # Statistical pooling layer
        if self.encoder_type == 'SP':
            w = torch.full_like(x, 1.0/x.size(2))          # uniform weights over time

        elif self.encoder_type == 'ASP':
            w = self.attention(x)                          # attentive weights over time

        mu = torch.sum(x*w, dim=2)
        sg = torch.sqrt((torch.sum((x**2)*w, dim=2) - mu**2).clamp(min=1e-5))

        x_pooled = torch.cat((mu, sg), dim=1)

        # Mean and variance branches (Gaussian posterior inference)
        phi_mean = self.fc_mean(x_pooled)
        phi_var = self.fc_var(x_pooled)  # Diagonal covariance Σs

        return phi_mean, phi_var


class MainModel(nn.Module):
    # Full computational graph including the neural network model and the cost function

    def __init__(self, model, trainfunc, **kwargs):
        super(MainModel, self).__init__();

        self.__S__ = model
        self.__L__ = trainfunc

    def forward(self, data, label=None):

        device = next(self.parameters()).device

        num_eval = data.size()[0]
        batch_size = data.size()[1]

        data = data.reshape(-1, data.size()[-1]).to(device)
        
        # ResNet now returns (mean, variance)
        outp_mean, outp_var = self.__S__.forward(data)

        if label == None:
            # Return both for uncertainty-aware scoring
            return outp_mean, outp_var

        else:
            # Average over multiple segments (num_eval)
            outp_mean = outp_mean.reshape(num_eval, batch_size, -1).mean(dim=0)
            outp_var = outp_var.reshape(num_eval, batch_size, -1).mean(dim=0)

            label = torch.as_tensor(label, device=device)

            # Pass mean and variance to UAAMSoftmaxLoss
            nloss, prec1 = self.__L__.forward(outp_mean, label, uncertainty=outp_var)

            return nloss, prec1


def train_network(train_loader, main_model, optimizer, scheduler, num_epoch, verbose=False):
    # Function to train model

    assert scheduler[1] in ['epoch', 'iteration']
    
    main_model.train()
    
    stepsize = train_loader.batch_size
    device   = next(main_model.parameters()).device

    loss    = 0
    top1    = 0
    counter = 0
    index   = 0

    for data, data_label in train_loader:

        data = data.transpose(1, 0)
        
        ###########################################################
        # Here is your code

        optimizer.zero_grad()

        nloss, prec1 = main_model(data, data_label.to(device))

        # a corrupted augmented sample can produce an infinite loss, such batch is skipped
        if not torch.isfinite(nloss):
            optimizer.zero_grad()
            continue

        nloss.backward()

        # gradient clipping keeps the augmented batches from blowing up the model
        torch.nn.utils.clip_grad_norm_(main_model.parameters(), max_norm=5.0)

        optimizer.step()

        loss    += nloss.detach().item()
        top1    += prec1.detach().item()
        counter += 1

        ###########################################################
        
        if verbose:
            print("Epoch {:1.0f}, Batch {:1.0f}, LR {:f} Loss {:f}, Accuracy {:2.3f}%".format(num_epoch, counter, optimizer.param_groups[0]['lr'], loss/counter, top1/counter))

        if scheduler[1] == 'iteration': scheduler[0].step()

    if scheduler[1] == 'epoch': scheduler[0].step()

    return (loss/counter, top1/counter)

def test_network(test_loader, main_model):
    # Function to test model
    
    main_model.eval()

    device  = next(main_model.parameters()).device

    loss    = 0
    top1    = 0
    counter = 0

    for data, data_label in test_loader:
        
        data = data.transpose(1, 0)
        
        ###########################################################
        # Here is your code

        with torch.no_grad():

            nloss, prec1 = main_model(data, data_label.to(device))

        loss    += nloss.detach().item()
        top1    += prec1.detach().item()
        counter += 1

        ###########################################################

    return (loss/counter, top1/counter)
