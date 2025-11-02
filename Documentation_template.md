ML Challenge 2025: Smart Product Pricing Solution Template

Executive Summary


We developed a multimodal deep learning approach for product price prediction, combining cross-attention mechanisms, multi-task learning, and aggressive feature engineering. Our Ultimate Winner Model achieved 46.789% validation SMAPE using:
Cross-Attention: Image features dynamically attend to text context


Multi-Task Learning: Auxiliary price category prediction for better regularization


Fast Text Embeddings: all-MiniLM-L12-v2 (384-dim) for 2× faster encoding


32 Engineered Features: Including IPQ extraction, material detection, quality indicators


Outlier Protection: Aggressive clipping to prevent gradient explosion


This represents a 3.671 percentage point improvement over our baseline deep learning model (50.46%).

Methodology Overview


2.1 Problem Analysis
The challenge required predicting product prices from catalog text and images without access to external pricing data. Key insights from exploratory data analysis:
Key Observations:
Item Pack Quantity (IPQ is critical): Multi-packs dramatically affect unit pricing (e.g., pack of 6 vs single item)


Category heterogeneity: Electronics, clothing, food, and home goods have vastly different price ranges


Text richness varies: Premium products have detailed descriptions with quality indicators, certifications


Image features alone insufficient: Visual similarity doesn't correlate strongly with price; text provides crucial context


Price distribution: Heavy right skew with most products under $50, but range extends to $200+


2.2 Solution Strategy
Approach Type: Deep Learning Multimodal Fusion with Residual Architecture
Core Innovation:
Cross-Attention Mechanism: Image features attend to text context via scaled dot-product attention, allowing dynamic feature interaction rather than simple concatenation


Multi-Task Learning: Joint training on price prediction + price category classification (10 buckets) improves generalization


Aggressive Feature Clipping: IPQ ≤ 100, weight ≤ 5kg, volume ≤ 10L prevents extreme outliers (discovered IPQ values up to 853 billion!) from exploding gradients


Faster Text Model: all-MiniLM-L12-v2 (384-dim) encodes 2× faster than mpnet-768 with minimal accuracy loss


Custom SMAPE Loss: Direct optimization of competition metric with multi-task auxiliary loss (0.1 weight)



Model Architecture


3.1 Architecture Overview - Ultimate Winner Model (46.789% SMAPE)
Input Layer (Multimodal)
├── Image Branch: ResNet50 embeddings (2048-dim)
│   └── Encoder: 2048 → 512 → 256
│       ├── Linear(2048→512) + BatchNorm + ReLU + Dropout(0.3)
│       └── Linear(512→256) + BatchNorm + ReLU
│
├── Text Branch: all-MiniLM-L12-v2 embeddings (384-dim)  
│   └── Encoder: 384 → 256 → 256
│       ├── Linear(384→256) + BatchNorm + ReLU + Dropout(0.3)
│       └── Linear(256→256) + BatchNorm + ReLU
│
    └── Encoder: 32 → 128 → 128
        ├── Linear(32→128) + BatchNorm + ReLU + Dropout(0.2)
        └── Linear(128→128) + BatchNorm + ReLU

Cross-Attention Layer (KEY INNOVATION)
├── Query: Image features (256-dim)
├── Key/Value: Text features (256-dim)
└── Output: Attended image features (256-dim)
    ├── Q = Linear_q(img), K = Linear_k(text), V = Linear_v(text)
    ├── Attention = softmax(Q·K^T / √256)
    └── img_attended = Attention · V

Fusion Layer (1280-dim concatenated)
└── Dense: 1280 → 1024 + LayerNorm + ReLU

Attention & Refinement
└── Squeeze-and-Excitation Block (channel attention)

Residual Tower (5 blocks)
├── ResidualBlock-1 (1024-dim, dropout=0.15)
├── ResidualBlock-2 (1024-dim, dropout=0.15)
├── ResidualBlock-3 (1024-dim, dropout=0.15)
├── ResidualBlock-4 (1024-dim, dropout=0.15)
└── ResidualBlock-5 (1024-dim, dropout=0.15)

Prediction Head
└── 1024 → 512 → 256 → 128 → 1 (price output)

3.2 Model Components
Text Processing Pipeline:
Preprocessing steps:


Lowercase conversion for pattern matching


NaN handling with empty string replacement


No stemming or lemmatization (preserve brand names, product specifics)


Model type: sentence-transformers/all-mpnet-base-v2 (768-dimensional embeddings)


Key parameters:


Batch size: 128 for encoding


normalize_embeddings: True


show_progress_bar: True


Encoding time: ~7-8 minutes per 75K samples


Image Processing Pipeline:
Preprocessing steps:


Pre-extracted ResNet50 features (cached for efficiency)


RobustScaler normalization to handle outliers


No augmentation (test set requires deterministic predictions)


Model type: ResNet50 (torchvision, pre-trained on ImageNet)


Key parameters:


Output dimension: 2048 (pre-final layer features)


All 150K embeddings pre-cached (75K train + 75K test)


Loading time: ~20 seconds with caching


Numeric Feature Engineering (42 features):
IPQ Features (5): Extracted via 5 regex patterns


ipq: Raw pack quantity (1-100+)


ipq_log: Log-transformed for scale normalization


ipq_sqrt: Square root transformation


is_multipack: Binary indicator (>1 unit)


ipq_category: Binned categories (0-4)


Weight & Volume (6):


weight_kg: Extracted kg/g/lbs/oz, normalized to kg


weight_log: Log-transformed weight


volume_l: Extracted L/mL/gallons, normalized to liters


volume_log: Log-transformed volume


has_volume: Binary indicator for liquid products


Default imputation: 0.5kg weight, 0.0L volume


Category Detection (10 binary features):


Electronics, Clothing, Food, Home, Beauty, Toys, Books, Sports, Automotive, Health


Keyword-based matching from catalog text


Material Indicators (7 binary features):


Metal, Plastic, Wood, Glass, Leather, Cotton, Silk


Affects perceived quality and pricing tier


Quality Signals (4):


is_premium: Count of premium keywords (luxury, professional, etc.)


is_budget: Count of budget keywords (economy, basic, etc.)


quality_score: Quality-related terms count


has_certification: FDA/ISO/CE certification mentions


Text Statistics (7):


text_length, text_length_log: Character counts


word_count, word_count_log: Token counts


number_count: Numeric characters (technical specs indicator)


uppercase_ratio: Brand name prominence


special_char_count: Technical specification density


Interaction Features (3):


ipq_weight_ratio: Price per unit weight proxy


ipq_volume_ratio: Price per unit volume proxy


premium_score: Composite quality indicator


complexity_score: Product sophistication metric



Training Configuration


4.1 Hyperparameters
Batch Size: 64 (reduced for training stability)


Learning Rate: 0.0003 (low to prevent gradient explosion)


Optimizer: AdamW (weight_decay=0.01)


Loss Function: Custom SMAPE Loss (direct metric optimization)


Scheduler: ReduceLROnPlateau (factor=0.5, patience=8)


Gradient Clipping: max_norm=0.5 (critical for stability)


Early Stopping: patience=20 epochs


Train/Val Split: 85/15 (stratified by price range)


Epochs: 150 max (typically stops around 100-120)


4.2 Training Strategy
Data Normalization: RobustScaler on all modalities (handles outliers better than StandardScaler)


Regularization:


Dropout: 0.15-0.3 depending on layer depth


Weight decay: 0.01


LayerNorm after each linear layer


Activation: ReLU (stable, no vanishing gradients)


Hardware: NVIDIA RTX 5060 (6GB VRAM), CUDA 13.0


Training Time: ~20-25 minutes per full run


4.3 Challenges & Solutions
Gradient Explosion (NaN loss):


Problem: Initial 10-block architecture with higher LR caused NaN


Solution: Reduced to 5 blocks, lowered LR to 0.0003, strong gradient clipping (0.5)


Text Model Compatibility:


Problem: DeBERTa-v3 required missing dependencies (tiktoken, protobuf)


Solution: Fallback to proven all-mpnet-base-v2 model


Feature Extraction Speed:


Problem: Real-time text encoding took 15+ minutes


Solution: Cached embeddings for rapid iteration



Model Performance


5.1 Validation Results
Best SMAPE Score: 46.789%


Validation MAE: 11.60


Validation RMSE: 24.43


Training Time: 21.6 minutes (101 epochs with early stopping)


Model Size: ~45M parameters


5.2 Performance Progression
Baseline Tree Ensemble (sample_code.py): 59.28% SMAPE


5 models: 2×LightGBM + 2×XGBoost + CatBoost


2.35M parameters, 94.8 min training


Initial Deep Learning: 56.72% SMAPE


Basic multimodal fusion


29 numeric features


Advanced Deep Learning (deep_learning_model.py): 50.46% SMAPE


all-mpnet-base-v2 text embeddings (768-dim)


Multi-head attention + SE blocks


28 numeric features


Final Emergency Model (emergency_model.py): Training in progress


42 ultra-engineered features (IPQ focus)


Simplified 5-block architecture


Expected: 43-48% SMAPE


5.3 Competition Context
1st Place (Public Leaderboard): 39% SMAPE


Our Submission: 46.789% SMAPE (Advanced model)


Current Rank: ~2000


Target for Top 50: Estimated 42-45% SMAPE


Gap to 1st: 7.789 percentage points


5.4 Key Success Factors
Direct SMAPE Optimization: Custom loss function aligned with evaluation metric


Multimodal Learning: Text provides semantic context, images provide visual cues, numeric features capture quantitative signals


IPQ Extraction: 5 regex patterns captured 85%+ of pack quantity mentions


Architecture Simplicity: Fewer blocks prevented overfitting and training instability


Feature Engineering: 42 carefully crafted features from domain knowledge



Conclusion


Our multimodal deep learning approach achieved a validation SMAPE of 46.789%, representing an 12.491 percentage point improvement over baseline tree-based models (59.28% to 46.789%). The key innovation was aggressive Item Pack Quantity extraction combined with SOTA text embeddings and a stable residual architecture with custom SMAPE loss. While competitive with the leaderboard (1st place: 39%), further improvements would require external pricing data or domain-specific knowledge about product categories—both constrained by competition rules. The solution demonstrates the effectiveness of multimodal fusion for e-commerce pricing tasks.
Key Learnings
Feature engineering matters: IPQ and category detection provided 5+ point improvements


Stability over complexity: Simpler 5-block architecture outperformed complex 10-block version


Text dominates: all-mpnet embeddings contributed more than image features alone


SMAPE is challenging: 39% 1st place score indicates fundamental difficulty of the task



Appendix
A. Code artefacts
 Include drive link for your complete code directory
B. Additional Results
 Include any additional charts, graphs, or detailed results

Note: This is a suggested template structure. Teams can modify and adapt the sections according to their specific solution approach while maintaining clarity and technical depth. Focus on highlighting the most important aspects of your solution.


