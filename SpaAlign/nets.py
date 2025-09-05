import torch.nn as nn
import torch
from torch.nn.utils.parametrizations import orthogonal
import torch.nn.functional as F

class GraphConv(nn.Module):
    def __init__(self, in_features, out_features):
        super(GraphConv, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.FloatTensor(in_features, out_features))
        self.bias = nn.Parameter(torch.FloatTensor(out_features))
        self.reset_parameters()

    def reset_parameters(self):

        nn.init.xavier_uniform_(self.weight)
        nn.init.zeros_(self.bias)

    def forward(self, x, adj):

        if not torch.is_tensor(adj):

            indices = adj._indices()
            values = adj._values()
            shape = adj.size()
            

            deg = torch.sparse.sum(adj, dim=1).to_dense()
            deg_inv_sqrt = torch.pow(deg + 1e-12, -0.5)
            deg_inv_sqrt = deg_inv_sqrt.unsqueeze(1)
            

            normalized_values = values * deg_inv_sqrt[indices[0]] * deg_inv_sqrt[indices[1]]
            adj = torch.sparse.FloatTensor(indices, normalized_values, shape)
        else:

            deg = torch.sum(adj, dim=1)
            deg_inv_sqrt = torch.pow(deg + 1e-12, -0.5)
            deg_inv_sqrt = deg_inv_sqrt.unsqueeze(1)
            adj = adj * deg_inv_sqrt * deg_inv_sqrt.t()

        support = torch.mm(x, self.weight)
        if torch.is_tensor(adj):
            output = torch.mm(adj, support)
        else:
            output = torch.sparse.mm(adj, support)
        
        return output + self.bias

class GCN(nn.Module):
    def __init__(self, input_dim, hidden_dim=64, output_dim=32):
        super(GCN, self).__init__()
        self.gc1 = GraphConv(input_dim, hidden_dim)
        self.gc2 = GraphConv(hidden_dim, output_dim)
        self.decoder = nn.Sequential(
            nn.Linear(output_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim)
        )
        
    def forward(self, x, adj):
        h = F.relu(self.gc1(x, adj))
        h = self.gc2(h, adj)
        return h
    
    def decode(self, h):
        return self.decoder(h)
    
    def get_embeddings(self, x, adj):
        return self.forward(x, adj)

class AE(nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        self.encoder = nn.Linear(in_features=kwargs["input_shape"], out_features=128)
        self.decoder = nn.Linear(in_features=128, out_features=kwargs["input_shape"])
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.encoder(x)
        x = self.relu(x)
        x = self.decoder(x)
        x = self.relu(x)
        return x

    def get_embeddings(self,x):
        x = self.encoder(x)
        x = self.relu(x)
        return x

class MLP(nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        self.layer1 = nn.Linear(kwargs["input_shape"], 32)
        self.layer3 = orthogonal(nn.Linear(kwargs["output_shape"], kwargs["output_shape"])) 
        self.layer4 = nn.Linear(32,kwargs["input_shape"])
        self.relu = nn.ReLU()
        self.tanh = nn.Tanh()
        self.dropout = nn.Dropout()


    def forward(self, x):
        x = self.layer1(x)
        x = self.layer3(x)
        x = self.layer4(x)
        return x

    def get_embeddings(self,x):
        x = self.layer3(self.layer1(x))
        return x

    
    def __repr__(self):
        return self.__class__.__name__ + ' (' \
               + str(self.in_features) + ' -> ' \
               + str(self.out_features) + ')'    


