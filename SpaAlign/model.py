from . nets import *
import torch
from torch import nn, optim
from . utils import calculate_affinity,target_distribution
import numpy as np
from sklearn.cluster import KMeans
from scipy.sparse import coo_matrix
from sklearn.preprocessing import StandardScaler
from itertools import combinations
from sklearn.decomposition import PCA
from itertools import combinations, chain
from tqdm import tqdm
import torch.nn.functional as F
from .contrastive_loss import do_CL,cdist_loss

class Args:
    def __init__(self, T=1.0, margin=1.0, normalize=True):
        self.T = T
        self.margin = margin
        self.normalize = normalize

class SpaAlign(nn.Module):
    def __init__(self, features, ind_views='all', combs='all', sparse=False, neighbors = None, device='cpu'):
        super(SpaAlign, self).__init__()
        self.device = device
        self.num_views = len(features)
        self.features = [torch.Tensor(i).to(self.device) for i in features] 
        self.sparse = sparse
        self.cluster_layer = None
        self.alpha = 1.0
        
        features = [StandardScaler().fit_transform(i) for i in features]
        if neighbors is None and self.sparse:
            neighbors=100
            
        adj = [calculate_affinity(i, sparse = self.sparse, neighbors=neighbors) for i in features]
        self.adj1 = adj
        pcs = [PCA(128).fit_transform(i) if i.shape[1] > 128 else i for i in features]
        self.pcs = [torch.Tensor(i).to(self.device) for i in pcs] 
        if not self.sparse:
          self.adj = [torch.Tensor(i).to(self.device) for i in adj]
        else:
          adj = [coo_matrix(i) for i in adj]
          indices = [torch.LongTensor(np.vstack((i.row, i.col))) for i in adj]
          values = [torch.FloatTensor(i.data) for i in adj]
          shape = [torch.Size(i.shape) for i in adj]
          self.adj = [torch.sparse.FloatTensor(indices[i], values[i], shape[i]).to(self.device) for i in range(len(adj))]

        if ind_views=='all':
            self.ind_views = list(range(len(self.pcs)))
        else:
            self.ind_views = ind_views   
        if combs=='all':
            self.combinations = list(combinations(list(range(len(self.pcs))),2))
        else:
            self.combinations = combs
        
    def _get_emb(self):

        [self.mlps[i].eval() for i in range(self.num_views)]
        
        # Obtain the embeddings of each view
        Y = [self.mlps[i].get_embeddings(self.pcs[i]) for i in range(self.num_views)]
        
        # Calculate the interaction between views
        if self.combinations is not None:
            interactions = [Y[i][:, :, None] * Y[j][:, None, :] for i, j in self.combinations]
            interactions = [i.reshape(i.shape[0], -1) for i in interactions]
            interactions = [torch.tensor(PCA(n_components=32).fit_transform(i.cpu().detach().numpy()), dtype=torch.float32).to(self.device) for i in interactions]
        Y = [Y[i] for i in self.ind_views]

        Y = torch.cat(Y, 1)
        Y = (Y - Y.mean(0)) / (Y.std(0) + 1e-6)

        if self.combinations is not None:
            interactions = torch.cat(interactions, 1)
            interactions = (interactions - interactions.mean(0)) / (interactions.std(0) + 1e-6)
            emb = torch.cat((Y, interactions), 1)
        else:
            emb = Y
            
        return emb

    def train(self, n_clusters=10, gamma=0.5, final_epochs=200, update_interval=1, tol=1e-4):
        # Initialize MLP models for each modality
        self.mlps = [MLP(input_shape=self.pcs[i].shape[1], output_shape=32).to(self.device) for i in range(len(self.pcs))]

        # Define the self-defined loss function (sc_loss)
        def sc_loss(A, Y):
            if not self.sparse:
                return (torch.triu(torch.cdist(Y, Y)) * torch.triu(A)).mean()
            else:
                row = A.coalesce().indices()[0]
                col = A.coalesce().indices()[1]
                rows1 = Y[row]
                rows2 = Y[col]
                dist = torch.norm(rows1 - rows2, dim=1)
                return (dist * A.coalesce().values()).mean()
        
        # --- Initial Training  (1000 epochs) ---
        print("--- Starting Phase 1: Initial Training ---")
        # Training loop for each modality
        for i in range(self.num_views):
            self.mlps[i].train()  # Set the model to training mode
            optimizer = optim.Adam(self.mlps[i].parameters(), lr=1e-3)

            # Training for 1000 epochs 
            for epoch in tqdm(range(1000), desc='Training network for modality ' + str(i + 1)):
                optimizer.zero_grad()

                # Forward pass through the MLP
                x_hat = self.mlps[i](self.pcs[i])

                # Get embeddings from MLP
                Y1 = self.mlps[i].get_embeddings(self.pcs[i])

                # Step 1: Compute MSE loss (original reconstruction loss)
                loss1 = nn.MSELoss()(self.pcs[i], x_hat)

                # Step 2: Compute the sparse contrastive loss (sc_loss)
                loss2 = sc_loss(self.adj[i], Y1)

                # Step 3: Compute the contrastive loss (CL_loss)
                # Calculate CL_loss between the embeddings of current modality and other modalities
                CL_loss, CD_loss = self.calculate_loss(Y1, self.pcs, self.adj, i)
                #CL_loss = 0
                #CD_loss = 0
                # Step 4: Total loss is a weighted sum of MSE loss, sc_loss, and contrastive loss
                total_loss = (loss1 + loss2 + 0.9 * CL_loss + 0.1 * CD_loss) / 2   # Adjust the weights as needed
                total_loss.backward()
                optimizer.step()
        
        if final_epochs ==0:
            [self.mlps[i].eval() for i in range(self.num_views)]
            Y = [self.mlps[i].get_embeddings(self.pcs[i]) for i in range(self.num_views)]
            if self.combinations is not None:
                interactions = [Y[i][:, :, None]*Y[j][:, None, :] for i,j in self.combinations]
                interactions = [i.reshape(i.shape[0],-1) for i in interactions]
                interactions = [torch.matmul(i,torch.pca_lowrank(i,q=32)[2]) for i in interactions]
            Y = [Y[i] for i in self.ind_views]
            Y = [StandardScaler().fit_transform(i.cpu().detach().numpy()) for i in Y]
            Y = np.concatenate(Y,1)
            if self.combinations is not None:
                interactions = [StandardScaler().fit_transform(i.cpu().detach().numpy()) for i in interactions]
                interactions = np.concatenate(interactions,1)
                emb = np.concatenate((Y,interactions),1)
            else:
                emb = Y
            self.emb = emb
        else:
            # --- Initialize the cluster centers ---
            print("\n--- Initializing cluster centers with KMeans ---")
            with torch.no_grad():
                initial_emb = self._get_emb().cpu().numpy()
            
            kmeans = KMeans(n_clusters, n_init=20, random_state=100)
            y_pred = kmeans.fit_predict(initial_emb)
            
            # Set the center point of KMeans as the initial value of the clustering layer
            cluster_centers = torch.tensor(kmeans.cluster_centers_, dtype=torch.float, device=self.device)
            print("Initial cluster centers (mean):", cluster_centers.mean().item())

            self.cluster_layer = nn.Parameter(cluster_centers)
            self.emb = initial_emb

            # ---  AEC Fine-tuning (200 epochs ---
            print("\n--- Starting Phase 2: AEC Fine-tuning ---")
            # Create a joint optimizer that includes all MLP parameters
            all_mlp_params = chain(*[mlp.parameters() for mlp in self.mlps])
            optimizer = optim.Adam(list(all_mlp_params) + [self.cluster_layer], lr=1e-4)
            
            y_pred_last = y_pred

            for epoch in tqdm(range(final_epochs), desc='AEC Fine-tuning'):
                # Regularly update the target distribution p
                if epoch % update_interval == 0:
                    with torch.no_grad():
                        emb_eval = self._get_emb()
                        q = 1.0 / (1.0 + torch.sum(torch.pow(emb_eval.unsqueeze(1) - self.cluster_layer, 2), 2) / self.alpha)
                        q = q.pow((self.alpha + 1.0) / 2.0)
                        q = (q.t() / torch.sum(q, 1)).t()
                        p = target_distribution(q)

                    # Evaluate clustering performance and check convergence
                    y_pred = q.cpu().numpy().argmax(1)
                    delta_label = np.sum(y_pred != y_pred_last).astype(np.float32) / y_pred.shape[0]
                    y_pred_last = y_pred
                    # Determine whether to end the training
                    if epoch > 0 and delta_label < tol:
                        print(f'Reached tolerance threshold ({tol}). Stopping training.')
                        break

                
                [self.mlps[i].train() for i in range(self.num_views)]
                optimizer.zero_grad()
                
                # Recalculate the embedding
                emb = self._get_emb()
                
                # Calculate the clustering loss (KL divergence)
                q_train = 1.0 / (1.0 + torch.sum(torch.pow(emb.unsqueeze(1) - self.cluster_layer, 2), 2) / self.alpha)
                q_train = q_train.pow((self.alpha + 1.0) / 2.0)
                q_train = (q_train.t() / torch.sum(q_train, 1)).t()
                loss_kl = F.kl_div(q_train.log(), p, reduction='batchmean')

                # Calculate the original loss (reconstruction loss + sc_loss)
                loss_orig = 0
                for i in range(self.num_views):
                    x_hat = self.mlps[i](self.pcs[i])
                    Y1 = self.mlps[i].get_embeddings(self.pcs[i])
                    loss1 = nn.MSELoss()(self.pcs[i], x_hat)
                    loss2 = sc_loss(self.adj[i], Y1)
                    CL_loss, CD_loss = self.calculate_loss(Y1, self.pcs, self.adj, i)
                    total_loss = (loss1 + loss2 + 0.9 * CL_loss + 0.1 * CD_loss) / 2
                    loss_orig += total_loss
                
                # Total combined loss
                total_loss = loss_orig + gamma * loss_kl

                total_loss.backward()
                optimizer.step()
                
            with torch.no_grad():
                self.emb = self._get_emb().cpu().numpy()

    def cluster(self, n_clusters=10):
      clusters = KMeans(n_clusters, random_state = 100).fit_predict(self.emb)
      self.clusters = clusters
      return clusters
    def calculate_loss(self, Y1, pcs, adj, i):
        """
        Helper function to compute the contrastive loss (CL_loss) and distance loss (CD_loss)
        """
        contrastive_loss = 0
        CL_loss = 0
        CD_loss = 0
        
        # Set hyperparameters (these may be different depending on your actual task)
        args = Args(T=1.0, margin=1.0, normalize=True)  # Example args for contrastive loss
        
        # Compute contrastive and distance losses between views
        for j in range(self.num_views):
            if i != j:
                # Get embeddings for other views
                other_embeddings = self.mlps[j].get_embeddings(pcs[j])
                
                # Calculate Contrastive Loss
                CL_loss_1 = do_CL(Y1, other_embeddings, args)
                CL_loss_2 = do_CL(other_embeddings, Y1, args)
                CL_loss += (CL_loss_1 + CL_loss_2) / 2  # Average the two directions of CL loss
                
                # Calculate Distance Loss
                CD_loss_1 = cdist_loss(Y1, other_embeddings, args)
                CD_loss_2 = cdist_loss(other_embeddings, Y1, args)
                CD_loss += (CD_loss_1 + CD_loss_2) / 2  # Average the two directions of CD loss

        # Return contrastive loss and distance loss
        return CL_loss, CD_loss
    