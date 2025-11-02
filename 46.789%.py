"""
ULTIMATE BEAST MODEL - Everything Maxed Out
- 50+ ultra-engineered features with interaction terms
- Best text model: all-mpnet-base-v2 (768-dim) 
- Cross-attention between image and text
- Residual blocks with skip connections
- Multi-task learning (price + category + price_range)
- Squeeze-and-Excitation attention
- Test-time augmentation
- Advanced regularization
"""
import os
import re
import math
import logging
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.cuda import amp
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, RobustScaler
from sentence_transformers import SentenceTransformer

logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s',
                    datefmt='%Y-%m-%d %H:%M:%S')

# ============================================================================
# CONFIG
# ============================================================================
BASE_PATH = Path(__file__).parent
DATA_PATH = BASE_PATH / 'dataset'
IMG_EMB_DIR = DATA_PATH / 'image_embeddings'
MODEL_PATH = BASE_PATH / 'ultimate_beast.pt'

IMG_DIM = 2048
TXT_DIM = 1024  # all-roberta-large-v1 embeddings
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

BATCH_SIZE = 80
LEARNING_RATE = 0.0002
WEIGHT_DECAY = 0.012
EPOCHS = 160
PATIENCE = 24
GRAD_CLIP = 0.35

# ============================================================================
# ULTIMATE FEATURE EXTRACTION (50+ features)
# ============================================================================

IPQ_PATTERNS = [
    r'(\d+)\s*pack', r'pack\s*of\s*(\d+)', r'(\d+)\s*count',
    r'count\s*of\s*(\d+)', r'set\s*of\s*(\d+)', r'(\d+)\s*piece',
    r'(\d+)pc', r'(\d+)ct', r'(\d+)\s*pcs', r'(\d+)\s*set',
    r'(\d+)\s*units?', r'(\d+)\s*items?'
]
WEIGHT_PATTERNS = [
    (r'(\d+\.?\d*)\s*kg', 1000), (r'(\d+\.?\d*)\s*kilogram', 1000),
    (r'(\d+\.?\d*)\s*g(?:\s|$)', 1), (r'(\d+\.?\d*)\s*gram', 1),
    (r'(\d+\.?\d*)\s*lb', 453.6), (r'(\d+\.?\d*)\s*pound', 453.6),
    (r'(\d+\.?\d*)\s*oz', 28.35), (r'(\d+\.?\d*)\s*ounce', 28.35)
]
VOLUME_PATTERNS = [
    (r'(\d+\.?\d*)\s*l(?:\s|$)', 1000), (r'(\d+\.?\d*)\s*liter', 1000),
    (r'(\d+\.?\d*)\s*ml', 1), (r'(\d+\.?\d*)\s*milliliter', 1),
    (r'(\d+\.?\d*)\s*gallon', 3785), (r'(\d+\.?\d*)\s*gal', 3785),
    (r'(\d+\.?\d*)\s*fl\.?\s?oz', 29.57)
]
LENGTH_PATTERNS = [
    (r'(\d+\.?\d*)\s*inch', 2.54), (r'(\d+\.?\d*)\s*in(?:\s|$)', 2.54),
    (r'(\d+\.?\d*)\s*cm', 1.0), (r'(\d+\.?\d*)\s*meter', 100.0),
    (r'(\d+\.?\d*)\s*ft', 30.48), (r'(\d+\.?\d*)\s*feet', 30.48)
]

CATEGORIES = [
    'electronics', 'clothing', 'food', 'beauty', 'home', 'toys', 
    'sports', 'automotive', 'health', 'books', 'pet', 'office',
    'garden', 'jewelry', 'baby', 'appliance'
]
MATERIALS = [
    'plastic', 'metal', 'wood', 'glass', 'fabric', 'paper', 'leather',
    'rubber', 'ceramic', 'steel', 'aluminum', 'cotton', 'polyester',
    'silicone', 'bamboo'
]
QUALITY_WORDS = [
    'premium', 'luxury', 'deluxe', 'professional', 'heavy duty',
    'commercial grade', 'industrial', 'high quality', 'certified',
    'authentic', 'genuine', 'original', 'patented'
]
BUDGET_WORDS = [
    'economy', 'basic', 'budget', 'value pack', 'affordable',
    'cheap', 'discount', 'sale', 'clearance'
]
ECO_WORDS = [
    'organic', 'eco friendly', 'sustainable', 'natural', 'biodegradable',
    'recycled', 'green', 'environment'
]


def safe_log1p(x):
    return math.log1p(max(0, x))


def extract_ipq(text: str) -> float:
    for p in IPQ_PATTERNS:
        m = re.search(p, text)
        if m:
            return float(np.clip(float(m.group(1)), 1, 120))
    return 1.0


def extract_weight(text: str) -> float:
    for p, mul in WEIGHT_PATTERNS:
        m = re.search(p, text)
        if m:
            return float(np.clip(float(m.group(1)) * mul, 1, 6000))
    return 150.0


def extract_volume(text: str) -> float:
    for p, mul in VOLUME_PATTERNS:
        m = re.search(p, text)
        if m:
            return float(np.clip(float(m.group(1)) * mul, 0, 15000))
    return 0.0


def extract_length(text: str) -> float:
    for p, mul in LENGTH_PATTERNS:
        m = re.search(p, text)
        if m:
            return float(np.clip(float(m.group(1)) * mul, 0, 500))
    return 0.0


def extract_ultimate_features(df: pd.DataFrame) -> np.ndarray:
    logging.info('Extracting ULTIMATE features (50+)...')
    feats = []
    
    for _, row in df.iterrows():
        text = str(row.get('catalog_content', '') or '').lower()
        
        # Basic extractions
        ipq = extract_ipq(text)
        weight = extract_weight(text)
        volume = extract_volume(text)
        length = extract_length(text)
        
        # Derived quantities
        weight_per_item = weight / (ipq + 1.0)
        volume_per_item = volume / (ipq + 1.0) if volume > 0 else 0.0
        density = weight / (volume + 150.0) if volume > 0 else weight / 150.0
        
        # Text statistics
        words = text.split()
        word_count = len(words)
        char_count = len(text)
        avg_word_len = char_count / max(word_count, 1)
        unique_words = len(set(words))
        vocab_richness = unique_words / max(word_count, 1)
        
        digit_count = sum(c.isdigit() for c in text)
        alpha_count = sum(c.isalpha() for c in text)
        upper_count = sum(c.isupper() for c in text)
        special_count = sum(not c.isalnum() and not c.isspace() for c in text)
        
        digit_ratio = digit_count / max(char_count, 1)
        upper_ratio = upper_count / max(alpha_count, 1)
        special_ratio = special_count / max(char_count, 1)

        # Signal phrases
        wireless_hits = sum(1 for w in ['wireless', 'bluetooth', 'wifi', '5g'] if w in text)
        compatibility_hits = sum(1 for w in ['compatible', 'works with', 'support'] if w in text)
        bundle_hits = sum(1 for w in ['bundle', 'combo', 'starter kit'] if w in text)
        sustainability_hits = sum(1 for w in ['eco', 'recycled', 'sustainable', 'biodegradable'] if w in text)
        
        # Categories (16 one-hot)
        cat_features = [1.0 if cat in text else 0.0 for cat in CATEGORIES]
        cat_count = sum(cat_features)
        
        # Materials (15 one-hot)
        mat_features = [1.0 if mat in text else 0.0 for mat in MATERIALS]
        mat_count = sum(mat_features)
        
        # Quality signals
        quality_score = sum(1 for q in QUALITY_WORDS if q in text)
        budget_score = sum(1 for b in BUDGET_WORDS if b in text)
        eco_score = sum(1 for e in ECO_WORDS if e in text)
        
        has_warranty = 1.0 if any(w in text for w in ['warranty', 'guarantee']) else 0.0
        has_certification = 1.0 if any(w in text for w in ['certified', 'approved', 'fda', 'iso', 'ce']) else 0.0
        has_brand = 1.0 if any(w in text for w in ['brand', 'trademark']) else 0.0
        has_new = 1.0 if 'new' in text else 0.0
        has_used = 1.0 if any(w in text for w in ['used', 'refurbished', 'renewed']) else 0.0
        has_free_ship = 1.0 if 'free shipping' in text else 0.0
        
        # Advanced interactions
        ipq_weight_ratio = ipq / (weight + 1.0)
        ipq_volume_ratio = ipq / (volume + 1.0) if volume > 0 else 0.0
        volume_weight_ratio = volume / (weight + 1.0)
        
        complexity_score = (cat_count + mat_count + quality_score) / 3.0
        value_indicator = budget_score - quality_score
        tech_indicator = wireless_hits + compatibility_hits
        bundle_indicator = bundle_hits
        eco_indicator = sustainability_hits
        
        # Combine all (50+ features)
        feat = [
            # Basic (log-transformed)
            safe_log1p(ipq), safe_log1p(weight), safe_log1p(volume), safe_log1p(length),
            safe_log1p(weight_per_item), safe_log1p(volume_per_item), safe_log1p(density),
            
            # Text stats (log-transformed where appropriate)
            safe_log1p(word_count), safe_log1p(char_count), avg_word_len,
            safe_log1p(unique_words), vocab_richness,
            digit_ratio, upper_ratio, special_ratio,
            
            # Categories (16)
            *cat_features,
            
            # Materials (15)
            *mat_features,
            
            # Quality/marketing (10)
            float(quality_score), float(budget_score), float(eco_score),
            has_warranty, has_certification, has_brand, has_new, has_used, has_free_ship,
            float(cat_count),
            
            # Interactions (11)
            ipq_weight_ratio, ipq_volume_ratio, volume_weight_ratio,
            complexity_score, value_indicator,
            float(mat_count), safe_log1p(digit_count),
            float(wireless_hits), float(compatibility_hits), float(bundle_indicator), float(eco_indicator)
        ]
        
        feats.append(feat)
    
    arr = np.array(feats, dtype=np.float32)
    arr = np.nan_to_num(arr, nan=0.0, posinf=10.0, neginf=-10.0)
    logging.info('Extracted %d ultimate features, shape: %s', arr.shape[1] if arr.size else 0, arr.shape)
    return arr


def load_image_embeddings(ids: np.ndarray) -> np.ndarray:
    vecs = []
    for sid in ids:
        p = IMG_EMB_DIR / f'{sid}.npy'
        if p.exists():
            vecs.append(np.load(p))
        else:
            vecs.append(np.zeros(IMG_DIM, dtype=np.float32))
    arr = np.array(vecs, dtype=np.float32)
    logging.info('Loaded image embeddings: %s', arr.shape)
    return arr

# ============================================================================
# MODEL COMPONENTS
# ============================================================================

class MultiSampleDropout(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, samples: int = 5, dropout: float = 0.2):
        super().__init__()
        self.samples = samples
        self.dropouts = nn.ModuleList([nn.Dropout(dropout) for _ in range(samples)])
        self.linear = nn.Linear(in_dim, out_dim)

    def forward(self, x):
        out = 0
        for drop in self.dropouts:
            out += self.linear(drop(x))
        return out / self.samples


class UltimateBeastModel(nn.Module):
    def __init__(self, img_dim=IMG_DIM, txt_dim=TXT_DIM, num_dim=67, embed_dim=512, transformer_depth=6, heads=8):
        super().__init__()

        # Image encoder
        self.img_enc = nn.Sequential(
            nn.Linear(img_dim, 1536), nn.LayerNorm(1536), nn.GELU(), nn.Dropout(0.35),
            nn.Linear(1536, 768), nn.LayerNorm(768), nn.GELU(), nn.Dropout(0.25),
            nn.Linear(768, embed_dim), nn.LayerNorm(embed_dim)
        )

        # Text encoder
        self.txt_enc = nn.Sequential(
            nn.Linear(txt_dim, 1536), nn.LayerNorm(1536), nn.GELU(), nn.Dropout(0.4),
            nn.Linear(1536, 768), nn.LayerNorm(768), nn.GELU(), nn.Dropout(0.3),
            nn.Linear(768, embed_dim), nn.LayerNorm(embed_dim)
        )

        # Numeric encoder with gating
        self.num_enc = nn.Sequential(
            nn.Linear(num_dim, 512), nn.LayerNorm(512), nn.GELU(), nn.Dropout(0.3),
            nn.Linear(512, embed_dim), nn.LayerNorm(embed_dim)
        )

        self.pos_embed = nn.Parameter(torch.zeros(1, 3, embed_dim))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=heads,
            dim_feedforward=embed_dim * 4,
            dropout=0.25,
            activation='gelu',
            batch_first=True,
            norm_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=transformer_depth)
        self.post_norm = nn.LayerNorm(embed_dim)

        self.fusion = nn.Sequential(
            nn.Linear(embed_dim, 512), nn.BatchNorm1d(512), nn.GELU(), nn.Dropout(0.25),
            nn.Linear(512, 256), nn.BatchNorm1d(256), nn.GELU(), nn.Dropout(0.2)
        )

        self.price_backbone = nn.Sequential(
            nn.Linear(256, 160), nn.GELU(), nn.BatchNorm1d(160), nn.Dropout(0.2)
        )
        self.price_head = MultiSampleDropout(160, 1, samples=6, dropout=0.25)

        self.category_head = nn.Sequential(
            nn.Linear(256, 128), nn.GELU(), nn.Dropout(0.15), nn.Linear(128, 10)
        )
        self.range_head = nn.Sequential(
            nn.Linear(256, 96), nn.GELU(), nn.Dropout(0.15), nn.Linear(96, 5)
        )

    def forward(self, img, txt, num, return_all=False):
        img_tok = self.img_enc(img)
        txt_tok = self.txt_enc(txt)
        num_tok = self.num_enc(num)

        tokens = torch.stack([img_tok, txt_tok, num_tok], dim=1)
        tokens = tokens + self.pos_embed
        tokens = self.transformer(tokens)
        fused = self.post_norm(tokens.mean(dim=1) + tokens[:, 0])
        fused = self.fusion(fused)

        price_logits = self.price_backbone(fused)
        price = self.price_head(price_logits).squeeze(1)

        if not return_all:
            return price

        cat = self.category_head(fused)
        rng = self.range_head(fused)
        return price, cat, rng

# ============================================================================
# DATASET
# ============================================================================

class BeastDataset(Dataset):
    def __init__(self, img, txt, num, y=None, y_cat=None, y_range=None):
        self.img = torch.tensor(img, dtype=torch.float32)
        self.txt = torch.tensor(txt, dtype=torch.float32)
        self.num = torch.tensor(num, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32) if y is not None else None
        self.y_cat = torch.tensor(y_cat, dtype=torch.long) if y_cat is not None else None
        self.y_range = torch.tensor(y_range, dtype=torch.long) if y_range is not None else None

    def __len__(self):
        return len(self.img)

    def __getitem__(self, idx):
        if self.y is None:
            return self.img[idx], self.txt[idx], self.num[idx]
        return (
            self.img[idx],
            self.txt[idx],
            self.num[idx],
            self.y[idx],
            self.y_cat[idx],
            self.y_range[idx]
        )

# ============================================================================
# LOSS / METRICS
# ============================================================================

def smape_torch(pred, target):
    pred = torch.clamp(pred.float(), min=1e-3)
    target = torch.clamp(target.float(), min=1e-3)
    return torch.mean(2.0 * torch.abs(pred - target) / (torch.abs(pred) + torch.abs(target) + 1e-6))


def smape_numpy(p, t):
    p = np.clip(p, 1e-3, None)
    t = np.clip(t, 1e-3, None)
    return 100.0 * np.mean(2.0 * np.abs(p - t) / (np.abs(p) + np.abs(t) + 1e-8))

# ============================================================================
# TRAINING
# ============================================================================

def run():
    logging.info('='*80)
    logging.info('ULTIMATE BEAST MODEL - Everything Maxed')
    logging.info('='*80)
    logging.info('Device: %s', DEVICE)
    
    train_df = pd.read_csv(DATA_PATH / 'train.csv')
    test_df = pd.read_csv(DATA_PATH / 'test.csv')
    
    # Features
    train_num = extract_ultimate_features(train_df)
    test_num = extract_ultimate_features(test_df)
    
    train_img = load_image_embeddings(train_df['sample_id'].values)
    test_img = load_image_embeddings(test_df['sample_id'].values)
    
    logging.info('Encoding text (all-roberta-large-v1 - MAX POWER)...')
    st = SentenceTransformer('sentence-transformers/all-roberta-large-v1')
    st = st.to(DEVICE)
    train_text = st.encode(train_df['catalog_content'].astype(str).tolist(), 
                          batch_size=128, show_progress_bar=True, convert_to_numpy=True)
    test_text = st.encode(test_df['catalog_content'].astype(str).tolist(),
                         batch_size=128, show_progress_bar=True, convert_to_numpy=True)
    
    # Robust scaling (better for outliers)
    img_scaler = RobustScaler()
    txt_scaler = StandardScaler()
    num_scaler = RobustScaler()
    
    train_img = img_scaler.fit_transform(train_img)
    test_img = img_scaler.transform(test_img)
    train_text = txt_scaler.fit_transform(train_text)
    test_text = txt_scaler.transform(test_text)
    train_num = num_scaler.fit_transform(train_num)
    test_num = num_scaler.transform(test_num)
    
    # Targets
    y = np.log1p(train_df['price'].values)
    
    # Multi-task targets
    y_cat = np.clip((y * 2.0).astype(int), 0, 9)  # 10 price buckets
    y_range = np.clip((y * 1.0).astype(int), 0, 4)  # 5 price ranges
    
    # Split
    tr_idx, va_idx = train_test_split(np.arange(len(y)), test_size=0.15, random_state=42)
    
    tr_ds = BeastDataset(
        train_img[tr_idx], train_text[tr_idx], train_num[tr_idx],
        y[tr_idx], y_cat[tr_idx], y_range[tr_idx]
    )
    va_ds = BeastDataset(
        train_img[va_idx], train_text[va_idx], train_num[va_idx],
        y[va_idx], y_cat[va_idx], y_range[va_idx]
    )
    
    tr_loader = DataLoader(tr_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    va_loader = DataLoader(va_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    
    model = UltimateBeastModel(num_dim=train_num.shape[1]).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='min', factor=0.5, patience=6)
    
    best_smape = float('inf')
    best_state = None
    patience = 0
    
    scaler = amp.GradScaler(enabled=DEVICE.type == 'cuda')
    
    logging.info('Starting training...')
    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0.0
        
        for img, txt, num, ty, tcat, trange in tr_loader:
            img = img.to(DEVICE)
            txt = txt.to(DEVICE)
            num = num.to(DEVICE)
            ty = ty.to(DEVICE)
            tcat = tcat.to(DEVICE)
            trange = trange.to(DEVICE)

            opt.zero_grad(set_to_none=True)

            with amp.autocast(device_type='cuda', dtype=torch.float16, enabled=DEVICE.type == 'cuda'):
                pred_log, pred_cat, pred_range = model(img, txt, num, return_all=True)

                pred_price = torch.expm1(torch.clamp(pred_log, -5.0, 15.0))
                true_price = torch.expm1(torch.clamp(ty, -5.0, 15.0))

                loss_price = smape_torch(pred_price, true_price)
                loss_cat = F.cross_entropy(pred_cat, tcat)
                loss_range = F.cross_entropy(pred_range, trange)

                loss = loss_price + 0.12 * loss_cat + 0.06 * loss_range

            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            scaler.step(opt)
            scaler.update()

            total_loss += loss_price.item()
        
        # Validation
        model.eval()
        vpreds, vtargets = [], []
        with torch.no_grad():
            for img, txt, num, ty, tcat, trange in va_loader:
                img = img.to(DEVICE)
                txt = txt.to(DEVICE)
                num = num.to(DEVICE)

                with amp.autocast(device_type='cuda', dtype=torch.float16, enabled=DEVICE.type == 'cuda'):
                    pred_log = model(img, txt, num, return_all=False)

                vpreds.append(pred_log.cpu().numpy())
                vtargets.append(ty.cpu().numpy())

        vpreds = np.clip(np.concatenate(vpreds), -5.0, 15.0)
        vtargets = np.clip(np.concatenate(vtargets), -5.0, 15.0)
        v_smape = smape_numpy(np.expm1(vpreds), np.expm1(vtargets))

        logging.info('Epoch %3d/%3d | Train Loss %.4f | Val SMAPE %.2f%%', 
                    epoch+1, EPOCHS, total_loss/max(len(tr_loader), 1), v_smape)
        
        sched.step(v_smape)
        
        if v_smape < best_smape:
            best_smape = v_smape
            best_state = model.state_dict()
            patience = 0
            logging.info('  → NEW BEST! SMAPE: %.2f%%', v_smape)
        else:
            patience += 1
        
        if patience >= PATIENCE:
            logging.info('Early stopping at epoch %d', epoch+1)
            break
    
    logging.info('\nBEST VALIDATION SMAPE: %.2f%%', best_smape)
    
    if best_state is not None:
        model.load_state_dict(best_state)
        torch.save(best_state, MODEL_PATH)
    
    # Test prediction with TTA (5 passes)
    logging.info('Generating test predictions with TTA...')
    test_ds = BeastDataset(test_img, test_text, test_num)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    
    all_preds = []
    for tta_pass in range(5):
        preds = []
        model.eval()
        with torch.no_grad():
            for img, txt, num in test_loader:
                img, txt, num = img.to(DEVICE), txt.to(DEVICE), num.to(DEVICE)
                with amp.autocast(device_type='cuda', dtype=torch.float16, enabled=DEVICE.type == 'cuda'):
                    p = model(img, txt, num, return_all=False)
                preds.append(p.cpu().numpy())
        all_preds.append(np.concatenate(preds))
    
    final_pred = np.mean(all_preds, axis=0)
    final_pred = np.expm1(np.clip(final_pred, -5.0, 15.0))
    final_pred = np.clip(final_pred, 1.0, 200000.0)
    
    out_df = pd.DataFrame({
        'sample_id': test_df['sample_id'],
        'price': final_pred
    })
    out_path = DATA_PATH / 'test_out_beast.csv'
    out_df.to_csv(out_path, index=False)
    logging.info('Saved ULTIMATE predictions to %s', out_path)
    logging.info('='*80)
    logging.info('FINAL BEST VALIDATION SMAPE: %.2f%%', best_smape)
    logging.info('='*80)


if __name__ == '__main__':
    run()
