import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class TemporalAttention(nn.Module):
    def __init__(self, hidden_size):
        super(TemporalAttention, self).__init__()
        self.query = nn.Linear(hidden_size, hidden_size)
        self.key = nn.Linear(hidden_size, hidden_size, bias=False)
        self.value = nn.Linear(hidden_size, hidden_size, bias=False)
        self.score_scale = 1.0 / math.sqrt(hidden_size)

    def forward(self, lstm_output):
        # lstm_output: [Batch, Seq, Hidden]
        # Self-attention over time
        q = self.query(lstm_output)
        k = self.key(lstm_output)
        v = self.value(lstm_output)
        
        # [Batch, Seq, H] x [Batch, H, Seq] -> [Batch, Seq, Seq]
        scores = torch.bmm(q, k.transpose(1, 2)) * self.score_scale
        attn_weights = F.softmax(scores, dim=-1)
        
        # [Batch, Seq, Seq] x [Batch, Seq, H] -> [Batch, Seq, H]
        context = torch.bmm(attn_weights, v)
        return context, attn_weights

class CrossModalAttention(nn.Module):
    def __init__(self, beh_dim, ctx_dim, out_dim):
        super(CrossModalAttention, self).__init__()
        self.query_proj = nn.Linear(beh_dim, out_dim)
        self.key_proj = nn.Linear(ctx_dim, out_dim)
        self.value_proj = nn.Linear(ctx_dim, out_dim)
        self.scale = 1.0 / math.sqrt(out_dim)
        self.out_proj = nn.Linear(out_dim, out_dim)

    def forward(self, beh_seq, ctx_seq):
        # beh_seq: [Batch, Seq, Beh_Dim] (Query)
        # ctx_seq: [Batch, Seq, Ctx_Dim] (Key/Value)
        
        Q = self.query_proj(beh_seq) # [B, S, Out]
        K = self.key_proj(ctx_seq)   # [B, S, Out]
        V = self.value_proj(ctx_seq) # [B, S, Out]
        
        # [B, S, Out] x [B, Out, S] -> [B, S, S]
        scores = torch.bmm(Q, K.transpose(1, 2)) * self.scale
        attn = F.softmax(scores, dim=-1)
        
        # [B, S, S] x [B, S, Out] -> [B, S, Out]
        context = torch.bmm(attn, V)
        return self.out_proj(context), attn

class HBT_TA(nn.Module):
    """
    Hybrid Behavioral Transformer with Temporal Attention.
    """
    def __init__(self, 
                 num_beh_features=12,
                 num_apps=50,
                 emb_dim=32,
                 lstm_hidden=64,
                 trans_heads=4,
                 trans_layers=2,
                 num_classes=2):
        super(HBT_TA, self).__init__()
        
        # 1. Behavioral Encoder (Bi-LSTM + Temporal Attention)
        self.beh_lstm = nn.LSTM(
            input_size=num_beh_features,
            hidden_size=lstm_hidden,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.2
        ) # Output dim: lstm_hidden * 2
        self.beh_dim = lstm_hidden * 2
        self.beh_temp_attn = TemporalAttention(self.beh_dim)
        
        # 2. Contextual Encoder (Transformer)
        self.app_embedding = nn.Embedding(num_apps + 1, emb_dim, padding_idx=0)
        encoder_layer = nn.TransformerEncoderLayer(d_model=emb_dim, nhead=trans_heads, batch_first=True)
        self.ctx_transformer = nn.TransformerEncoder(encoder_layer, num_layers=trans_layers)
        
        # 3. Fusion (Cross Attention)
        # Query: Behavioral, Key/Value: Contextual
        self.fusion_dim = 64
        self.cross_attn = CrossModalAttention(self.beh_dim, emb_dim, self.fusion_dim)
        
        # 4. Classification Head
        self.fc1 = nn.Linear(self.beh_dim + self.fusion_dim, 64)
        self.dropout = nn.Dropout(0.3)
        self.fc2 = nn.Linear(64, num_classes)
        
    def forward(self, x_beh, x_ctx):
        # x_beh: [Batch, Seq, Feats]
        # x_ctx: [Batch, Seq] (App Indices)
        
        # Behavioral Path
        h_beh_seq, _ = self.beh_lstm(x_beh) # [Batch, Seq, Beh_Dim]
        h_beh_att, temp_weights = self.beh_temp_attn(h_beh_seq)
        # We take the Global Average Pooling of the attended sequence or the last state?
        # The prompt says "Apply Temporal Attention" -> usually aggregates to a single vector, 
        # BUT for Cross-Attention we need a sequence? 
        # Prompt: "Fusion Layer: Apply Cross-Attention between behavioral and contextual embeddings"
        # If we cross-attend sequences, we get a sequence. Let's keep it as sequence for fusion.
        
        # Contextual Path
        h_ctx = self.app_embedding(x_ctx) # [Batch, Seq, Emb]
        h_ctx = self.ctx_transformer(h_ctx) # [Batch, Seq, Emb]
        
        # Fusion
        # Q = Behavioral Sequence, K/V = Contextual Sequence
        # Attend to context *based on* behavior
        fused_seq, cross_weights = self.cross_attn(h_beh_seq, h_ctx) # [Batch, Seq, Fusion_Dim]
        
        # Final Aggregation (e.g., Global Max Pooling or Last State)
        # Concatenate Behavioral + Fused
        combined_seq = torch.cat([h_beh_seq, fused_seq], dim=-1) # [Batch, Seq, Beh+Fusion]
        
        # Pooling (Max over time often works best for detection)
        pooled = torch.max(combined_seq, dim=1)[0]
        
        # Head
        x = F.relu(self.fc1(pooled))
        x = self.dropout(x)
        logits = self.fc2(x)
        
        return logits, temp_weights, cross_weights
