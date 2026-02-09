# Transformer Implementation Guide

## Overview of Implementation

This implementation creates a fully functional Transformer model (based on GPT-2) with comprehensive visualizations. Here's a detailed breakdown of each component:

---

## 1. EMBEDDINGS - Converting Text to Numbers

### TokenEmbedding Class
```python
# Lookup table: vocab_size × embedding_dim
token_embedding = np.random.randn(vocab_size, n_embd)

# For input "cat":
# token_id = 42
# embedding = token_embedding[42]  # Shape: (768,)
```

**How it works:**
- Each token ID maps to a unique 768-dimensional vector
- These vectors are learned during training
- Similar tokens (e.g., "cat", "dog") learn similar vectors

### PositionalEmbedding Class
```python
# Position lookup: max_seq_len × embedding_dim
position_embedding = np.random.randn(1024, n_embd)

# For position 5:
# pos_embedding = position_embedding[5]  # Shape: (768,)
```

**How it works:**
- Each position (0, 1, 2, ...) has a learned vector
- Tells the model "where" a token is in the sequence
- Without this, "I eat fish" = "fish eat I" (no order)

### Combined Embedding
```python
# Final embedding = token + position
x = token_embeddings + position_embeddings
```

---

## 2. ATTENTION HEAD - The Core Mechanism

### Single Attention Head Implementation

```python
class AttentionHead:
    def forward(self, x):
        # Step 1: Create Q, K, V
        Q = x @ self.W_q  # "What am I looking for?"
        K = x @ self.W_k  # "What do I have?"
        V = x @ self.W_v  # "What do I return?"
        
        # Step 2: Compute attention scores
        scores = (Q @ K.T) / sqrt(head_dim)
        # Dot product measures similarity
        
        # Step 3: Apply causal mask
        mask = upper_triangular_mask(-inf)
        scores = scores + mask
        # Prevents seeing future tokens
        
        # Step 4: Softmax (convert to probabilities)
        attention_weights = softmax(scores)
        # Each row sums to 1.0
        
        # Step 5: Weighted sum of values
        output = attention_weights @ V
        
        return output, attention_weights
```

### Mathematical Breakdown

**Query-Key Similarity:**
```
For each token i attending to token j:
score[i,j] = (Q[i] · K[j]) / sqrt(d_k)

Example:
Q[2] = [0.5, 0.3, -0.2, ...]  (for "sat")
K[1] = [0.4, 0.1, 0.3, ...]   (for "cat")

score[2,1] = (0.5*0.4 + 0.3*0.1 + -0.2*0.3 + ...) / sqrt(64)
           = similarity_between_sat_and_cat
```

**Causal Masking:**
```
Original scores:           After masking:
     0   1   2                  0    1    2
0 [ 2.1 3.4 1.8 ]         0 [ 2.1  -∞   -∞  ]
1 [ 1.5 4.2 2.7 ]   →     1 [ 1.5  4.2  -∞  ]
2 [ 3.1 2.8 3.9 ]         2 [ 3.1  2.8  3.9 ]

Position 2 can only see 0, 1, 2 (past and present)
Position 1 can only see 0, 1
Position 0 can only see 0
```

**Softmax Normalization:**
```
Input:  [2.1, -∞, -∞]
        ↓
Exp:    [8.17, 0, 0]
        ↓
Sum:    8.17
        ↓
Divide: [1.0, 0, 0]

This creates a probability distribution
```

**Weighted Sum:**
```
attention_weights = [0.3, 0.5, 0.2]
V = [[1.0, 2.0, ...],   (value for token 0)
     [1.5, 1.8, ...],   (value for token 1)
     [0.8, 2.2, ...]]   (value for token 2)

output = 0.3 * V[0] + 0.5 * V[1] + 0.2 * V[2]
       = [0.3*1.0 + 0.5*1.5 + 0.2*0.8, 
          0.3*2.0 + 0.5*1.8 + 0.2*2.2, ...]
```

---

## 3. MULTI-HEAD ATTENTION

### Why Multiple Heads?

Different heads can specialize:

**Head 1 - Syntactic:**
```
Input: "The cat sat on the mat"

Attention from "sat":
The  cat  sat  on  the  mat
0.1  0.6  0.3  0   0    0    ← Focuses on subject "cat"
```

**Head 2 - Positional:**
```
Attention from "sat":
The  cat  sat  on  the  mat
0    0.1  0.4  0.5  0    0    ← Focuses on next word "on"
```

**Head 3 - Semantic:**
```
Attention from "mat":
The  cat  sat  on  the  mat
0.1  0.2  0.1  0   0.2  0.4  ← Connects "cat" and "mat" (both objects)
```

### Implementation

```python
class MultiHeadAttention:
    def forward(self, x):
        # Run all heads in parallel
        head_outputs = []
        for head in self.heads:  # 12 heads in GPT-2
            output, attention = head.forward(x)
            head_outputs.append(output)  # Each: [seq_len, 64]
        
        # Concatenate: 12 × 64 = 768
        concat = np.concatenate(head_outputs, axis=-1)
        
        # Final projection
        output = concat @ self.W_o
        
        return output
```

**Dimension tracking:**
```
Input:  [seq_len, 768]
  ↓
Split into 12 heads (mentally)
  ↓
Each head processes independently:
  Head 1: [seq_len, 768] → [seq_len, 64]
  Head 2: [seq_len, 768] → [seq_len, 64]
  ...
  Head 12: [seq_len, 768] → [seq_len, 64]
  ↓
Concatenate: [seq_len, 768] (12 × 64)
  ↓
Project: [seq_len, 768]
  ↓
Output: [seq_len, 768]
```

---

## 4. MLP (FEED-FORWARD NETWORK)

### Architecture

```python
class MLP:
    def forward(self, x):
        # Expand
        hidden = x @ W1 + b1  # [seq_len, 768] → [seq_len, 3072]
        
        # Non-linearity
        hidden = gelu(hidden)
        
        # Compress
        output = hidden @ W2 + b2  # [seq_len, 3072] → [seq_len, 768]
        
        return output
```

### GELU Activation

```python
def gelu(x):
    return 0.5 * x * (1 + tanh(sqrt(2/π) * (x + 0.044715 * x³)))
```

**Comparison with ReLU:**
```
Input:  -2.0  -1.0  -0.5   0.0   0.5   1.0   2.0
        
ReLU:    0.0   0.0   0.0   0.0   0.5   1.0   2.0
         (hard cutoff at 0)

GELU:   -0.05 -0.16 -0.15  0.0   0.35  0.84  1.96
         (smooth, allows small negatives)
```

**Why GELU?**
- Smooth everywhere (good for gradients)
- Allows small negative values (preserves information)
- Empirically better for Transformers
- Probabilistic interpretation

### Why 4x Expansion?

```
768 → 3072 → 768

Analogy: Compression algorithm
1. Expand data into large space (3072 dims)
2. Apply non-linearity (create complex patterns)
3. Compress back (distill useful features)

Each token is processed independently, allowing the model to:
- Store factual knowledge
- Perform reasoning
- Transform representations
```

---

## 5. LAYER NORMALIZATION

### Implementation

```python
def layer_norm(x):
    mean = np.mean(x, axis=-1, keepdims=True)
    var = np.var(x, axis=-1, keepdims=True)
    
    normalized = (x - mean) / sqrt(var + eps)
    
    # Learnable scaling and shifting
    return gamma * normalized + beta
```

### Example

```python
# Before normalization
x = [3.2, 5.8, 2.1, 7.4, 4.5]

mean = 4.6
var = 3.5
std = 1.87

# After normalization
normalized = [
    (3.2 - 4.6) / 1.87 = -0.75,
    (5.8 - 4.6) / 1.87 =  0.64,
    (2.1 - 4.6) / 1.87 = -1.34,
    (7.4 - 4.6) / 1.87 =  1.50,
    (4.5 - 4.6) / 1.87 = -0.05
]

# Now: mean ≈ 0, std ≈ 1
```

**Benefits:**
- Prevents activation explosion/vanishing
- Speeds up training
- Reduces sensitivity to initialization
- Applied before attention and MLP

---

## 6. RESIDUAL CONNECTIONS

### Implementation

```python
# In transformer block:

# Attention with residual
normed = layer_norm(x)
attn_out = attention(normed)
x = x + attn_out  # ← RESIDUAL

# MLP with residual  
normed = layer_norm(x)
mlp_out = mlp(normed)
x = x + mlp_out  # ← RESIDUAL
```

### Why They Matter

**Without residuals (deep network):**
```
Input → Layer1 → Layer2 → ... → Layer12 → Output

Problem: Information from input degrades
After 12 transformations, original signal is lost
```

**With residuals:**
```
Input ──────┬─→ Layer1 ──┬─→ Layer2 ──┬─→ ... ──→ Output
            └────────────┘             └──────────┘
            (shortcuts preserve info)

Each layer learns refinements, not complete transformations
```

**Mathematical view:**
```
Without residual:
output = f(x)

With residual:
output = x + f(x)

If f(x) ≈ 0, output ≈ x (identity mapping is easy to learn)
Layers can choose how much to modify
```

---

## 7. COMPLETE TRANSFORMER BLOCK

### Full Implementation

```python
class TransformerBlock:
    def forward(self, x):
        # 1. Layer norm + attention + residual
        normed_x = self.ln1(x)
        attn_output = self.attention(normed_x)
        x = x + attn_output  # Residual
        
        # 2. Layer norm + MLP + residual
        normed_x = self.ln2(x)
        mlp_output = self.mlp(normed_x)
        x = x + mlp_output  # Residual
        
        return x
```

### Data Flow

```
Input: [seq_len, 768]
  ↓
┌─────────────────────────────┐
│ Layer Norm 1                │
│   mean/var normalize        │
└─────────────────────────────┘
  ↓
┌─────────────────────────────┐
│ Multi-Head Attention        │
│   12 parallel heads         │
│   Q, K, V projections       │
│   Attention scores          │
│   Weighted sum of values    │
└─────────────────────────────┘
  ↓
[Add residual connection]
  ↓
┌─────────────────────────────┐
│ Layer Norm 2                │
└─────────────────────────────┘
  ↓
┌─────────────────────────────┐
│ MLP                         │
│   Expand: 768 → 3072        │
│   GELU activation           │
│   Compress: 3072 → 768      │
└─────────────────────────────┘
  ↓
[Add residual connection]
  ↓
Output: [seq_len, 768]
```

---

## 8. STACKING BLOCKS

### GPT-2 Architecture

```python
class GPT2Model:
    def forward(self, token_ids):
        # Embeddings
        x = token_embedding[token_ids]
        x = x + position_embedding[0:len(token_ids)]
        
        # 12 transformer blocks
        for block in self.blocks:  # 12 iterations
            x = block.forward(x)
        
        # Final layer norm
        x = self.ln_f(x)
        
        # Language modeling head
        logits = x @ self.lm_head
        
        return logits
```

### Progressive Refinement

```
Input: "The cat sat"

Embedding: [basic word vectors]
  ↓
Block 1: [local patterns, nearby words]
  ↓
Block 2: [simple syntax, immediate dependencies]
  ↓
Block 3: [short-range relationships]
  ↓
Block 4-6: [medium-range context, grammar]
  ↓
Block 7-9: [long-range dependencies, semantics]
  ↓
Block 10-12: [high-level meaning, abstract concepts]
  ↓
Output: [rich contextual representation]
```

**Empirical observations:**
- Early blocks: more syntactic
- Middle blocks: mix of syntax and semantics
- Late blocks: more semantic, abstract

---

## 9. LANGUAGE MODELING HEAD

### Converting Hidden States to Predictions

```python
# After all transformer blocks:
# x shape: [seq_len, 768]

# Project to vocabulary size
logits = x @ lm_head  # [seq_len, vocab_size]

# Get logits for last token (what comes next)
last_logits = logits[-1]  # [vocab_size]

# Apply temperature
last_logits = last_logits / temperature

# Softmax to get probabilities
probabilities = softmax(last_logits)
```

### Temperature Effect

```
Original logits: [5.2, 3.8, 2.1, 1.5, ...]

Temperature = 0.5 (confident):
  Scaled: [10.4, 7.6, 4.2, 3.0, ...]
  Probs:  [0.85, 0.10, 0.03, 0.02, ...]  ← Peaked

Temperature = 1.0 (balanced):
  Scaled: [5.2, 3.8, 2.1, 1.5, ...]
  Probs:  [0.60, 0.25, 0.10, 0.05, ...]  ← Moderate

Temperature = 2.0 (creative):
  Scaled: [2.6, 1.9, 1.05, 0.75, ...]
  Probs:  [0.40, 0.30, 0.15, 0.15, ...]  ← Flatter
```

---

## 10. SAMPLING STRATEGIES

### Greedy Sampling
```python
next_token = np.argmax(probabilities)
# Always picks highest probability
# Deterministic, safe, but can be repetitive
```

### Top-k Sampling
```python
top_k_indices = np.argsort(probabilities)[-k:]
filtered_probs = probabilities[top_k_indices]
filtered_probs /= filtered_probs.sum()  # Renormalize

next_token = np.random.choice(top_k_indices, p=filtered_probs)
```

### Top-p (Nucleus) Sampling
```python
sorted_indices = np.argsort(probabilities)[::-1]
cumsum = np.cumsum(probabilities[sorted_indices])

# Keep tokens until cumsum >= p
cutoff = np.searchsorted(cumsum, p)
nucleus_indices = sorted_indices[:cutoff]

filtered_probs = probabilities[nucleus_indices]
filtered_probs /= filtered_probs.sum()

next_token = np.random.choice(nucleus_indices, p=filtered_probs)
```

### Comparison

```
Probabilities: [0.40, 0.25, 0.15, 0.10, 0.05, 0.03, 0.02, ...]

Greedy:
  Always picks token 0 (40%)

Top-k (k=3):
  Keeps: [0.40, 0.25, 0.15]
  Renormalize: [0.50, 0.31, 0.19]
  Sample from these 3

Top-p (p=0.9):
  Cumsum: [0.40, 0.65, 0.80, 0.90, ...]
  Keeps first 4 tokens (sum = 0.90)
  Renormalize: [0.44, 0.28, 0.17, 0.11]
  Sample from these 4
```

---

## 11. COMPUTATIONAL COMPLEXITY

### Per-Layer Complexity

**Self-Attention:**
```
Q, K, V projections: 3 × (seq_len × n_embd × head_dim × n_heads)
                   = 3 × (n × d × d)
                   = O(n × d²)

Attention scores: seq_len × seq_len × head_dim × n_heads
                = O(n² × d)

Dominant: O(n² × d) for long sequences
```

**MLP:**
```
First linear:  seq_len × n_embd × (4 × n_embd)
             = O(n × d²)

Second linear: seq_len × (4 × n_embd) × n_embd
             = O(n × d²)

Total: O(n × d²)
```

**Per Block:**
```
Attention: O(n² × d)
MLP:       O(n × d²)

For n < d (typical), attention dominates
For n > d (long sequences), attention is bottleneck
```

---

## 12. MEMORY REQUIREMENTS

### Model Parameters (GPT-2 Small)

```
Token embeddings:      50,257 × 768 = 38.6M
Position embeddings:    1,024 × 768 = 0.8M

Per block (12 blocks):
  Attention QKV:      3 × (768 × 768) = 1.8M
  Attention output:   768 × 768 = 0.6M
  MLP first layer:    768 × 3072 = 2.4M
  MLP second layer:   3072 × 768 = 2.4M
  Layer norms:        Small (< 0.1M)
  
  Per block total: ~7.2M
  All 12 blocks: ~86.4M

LM head:              768 × 50,257 = 38.6M

Total: ~117 million parameters
Size: ~468 MB (float32)
```

### Activation Memory (during forward pass)

```
For sequence length n = 512:

Embeddings:           512 × 768 = 0.4M
Per block:
  Attention cache:    512 × 512 × 12 = 3.1M
  Hidden states:      512 × 768 = 0.4M
  
All 12 blocks:        ~42M values

With float32: ~168 MB activations
```

---

## 13. KEY INSIGHTS

### Why Transformers Work

**1. Parallel Processing:**
- All positions processed simultaneously
- Unlike RNNs (sequential)
- Enables GPU acceleration

**2. Long-Range Dependencies:**
- Attention can connect any two positions
- Unlike CNNs (limited receptive field)
- Direct path between distant words

**3. Flexible Context:**
- Learned attention patterns
- Different heads for different relationships
- Adaptive to input

**4. Scalability:**
- Architecture scales well
- More layers = richer representations
- More parameters = more capacity

### Common Misconceptions

**Misconception 1:** "Attention computes similarity"
- **Reality:** Attention learns what to attend to
- Similarity is just the mechanism
- Q and K are learned transformations

**Misconception 2:** "All heads do the same thing"
- **Reality:** Heads specialize through training
- Different patterns in different heads
- Diversity is key to expressiveness

**Misconception 3:** "Residuals are optional"
- **Reality:** Critical for deep networks
- Enable gradient flow
- Without them, performance degrades severely

**Misconception 4:** "Position encoding is simple"
- **Reality:** Crucial for sequence understanding
- Many variants (learned, sinusoidal, RoPE)
- Active area of research

---

## 14. OPTIMIZATION TRICKS (Not in Simple Version)

### Techniques in Production Models

**1. Key-Value Caching:**
```python
# During generation, cache previous K, V
# Only compute for new token
# Huge speedup for long sequences
```

**2. Flash Attention:**
```python
# Fused attention kernel
# Reduces memory IO
# 2-4x speedup
```

**3. Gradient Checkpointing:**
```python
# Trade compute for memory
# Recompute activations during backward
# Enables training larger models
```

**4. Mixed Precision:**
```python
# Use float16 for most operations
# Keep critical parts in float32
# 2x memory savings
```

---

## 15. TRAINING VS INFERENCE

### Training Mode

```python
# Use ALL tokens in sequence
for i in range(seq_len - 1):
    input_tokens = sequence[0:i+1]
    target = sequence[i+1]
    
    logits = model(input_tokens)
    loss = cross_entropy(logits[-1], target)
    
# Parallel: all positions at once
```

### Inference Mode (Generation)

```python
# Generate one token at a time
generated = initial_tokens

for _ in range(max_new_tokens):
    logits = model(generated)
    next_token = sample(logits[-1])
    generated.append(next_token)
    
# Sequential: must wait for each token
```

---

## CONCLUSION

This implementation demonstrates:
- ✅ Complete forward pass from text to predictions
- ✅ Self-attention mechanism with masking
- ✅ Multi-head attention for diverse patterns  
- ✅ MLP for token-wise refinement
- ✅ Residual connections and layer normalization
- ✅ Multiple sampling strategies
- ✅ Interactive visualization

**Key Takeaways:**
1. Transformers convert text → numbers → refined representations → predictions
2. Self-attention lets tokens share information selectively
3. Multiple heads capture diverse patterns
4. Stacked blocks progressively enrich representations
5. Residual connections enable deep architectures
6. Temperature and sampling balance quality and diversity

**For Production Use:**
Use Hugging Face Transformers library, not this educational implementation!
