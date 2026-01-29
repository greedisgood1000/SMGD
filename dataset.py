"""Dataset Module for SMGD Framework"""

import torch
from torch.utils.data import Dataset
from torch_geometric.data import Batch


class DualGraphDataset(Dataset):
    """Dual-graph dataset for multi-modal brain network analysis."""
    
    def __init__(self):
        self.graph_v1 = []  # FC graphs
        self.graph_v2 = []  # SS graphs
        self.covariates = []
        self.labels = []

    def add_sample(self, graph_v1, graph_v2, covariates, label):
        self.graph_v1.append(graph_v1)
        self.graph_v2.append(graph_v2)
        self.covariates.append(covariates)
        self.labels.append(label)

    def save(self, filepath):
        if isinstance(self.labels, list) and len(self.labels) > 0:
            if torch.is_tensor(self.labels[0]):
                self.labels = torch.cat(self.labels, dim=0)
            else:
                self.labels = torch.tensor(self.labels)
        
        torch.save({
            'graph_v1': self.graph_v1,
            'graph_v2': self.graph_v2,
            'covariates': self.covariates,
            'labels': self.labels
        }, filepath)

    def load(self, filepath):
        data = torch.load(filepath, weights_only=False)
        self.graph_v1 = data.get('graph_v1', data.get('GraphFC', []))
        self.graph_v2 = data.get('graph_v2', data.get('GraphGM', []))
        self.covariates = data.get('covariates', data.get('info', []))
        self.labels = data['labels']

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        label = self.labels[index]
        if torch.is_tensor(label):
            label = label.item()
        
        return {
            'graph_v1': self.graph_v1[index],
            'graph_v2': self.graph_v2[index],
            'covariates': self.covariates[index],
            'label': torch.LongTensor([label])
        }


def collate_fn(batch):
    """Collate function for DataLoader."""
    return {
        'graph_v1': Batch.from_data_list([item['graph_v1'] for item in batch]),
        'graph_v2': Batch.from_data_list([item['graph_v2'] for item in batch]),
        'covariates': torch.stack([item['covariates'] for item in batch]),
        'labels': torch.cat([item['label'] for item in batch])
    }
