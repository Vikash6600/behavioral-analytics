from sklearn.preprocessing import LabelEncoder
import numpy as np
import joblib
import os

class AppEncoder:
    def __init__(self):
        self.le = LabelEncoder()
        
    def fit(self, app_names):
        # Add 'Unknown' or Padding placeholder
        unique_apps = np.unique(list(app_names) + ['<PAD>', '<UNK>'])
        self.le.fit(unique_apps)
        
    def transform(self, app_names):
        # Handle unseen labels by mapping to <UNK>
        mapping = dict(zip(self.le.classes_, self.le.transform(self.le.classes_)))
        unk_idx = mapping.get('<UNK>')
        return [mapping.get(app, unk_idx) for app in app_names]
        
    def save(self, path):
        joblib.dump(self.le, path)
        
    def load(self, path):
        self.le = joblib.load(path)
        
    def inverse_transform(self, indices):
        return self.le.inverse_transform(indices)

    @property
    def num_classes(self):
        return len(self.le.classes_)
