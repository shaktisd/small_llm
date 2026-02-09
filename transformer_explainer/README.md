# Transformer Explainer - Interactive Educational Tool

A comprehensive, interactive Streamlit application that demonstrates how Transformer models (like GPT-2) work internally. This tool visualizes every step of the text generation process, from embeddings through attention mechanisms to final token selection.

## 🎯 Overview

Transformers are the foundation of modern AI models like ChatGPT, Claude, and Gemini. This explainer breaks down the architecture into digestible pieces, showing exactly how a trained model generates text step-by-step.

**Core Question:** "What is the most probable next word that will follow this input?"

## 🚀 Quick Start

### Installation

```bash
# Install required packages
pip install streamlit numpy torch plotly

# Run the application
streamlit run transformer_explainer.py
```

### Usage

1. Enter your text in the input box (e.g., "The cat sat on the")
2. Adjust model settings in the sidebar (layers, heads, temperature)
3. Click through the visualizations to see each processing step
4. Watch the model predict the next token!

## 📚 How It Works - Detailed Breakdown

### 1. Tokenization & Embedding (Step 1)

#### **What Happens:**
Text is converted into numerical representations that the model can process.

#### **Process:**

**a) Tokenization**
- Input text is split into small units called "tokens"
- Each token gets a unique ID from the vocabulary
- Example: "The cat sat" → [15, 7, 42, 89, 34]

**b) Token Embedding**
- Each token ID is mapped to a 768-dimensional vector
- This mapping comes from a learned lookup table
- These vectors capture semantic meaning
- Example: "cat" and "dog" have similar vectors (both are animals)

**c) Positional Encoding**
- Position information is added to each token
- Without this, "cat ate mouse" = "mouse ate cat" (order matters!)
- GPT-2 uses learned positional embeddings
- Each position (0, 1, 2, ...) has its own 768-dimensional vector
- Final embedding = Token Embedding + Positional Embedding

#### **Why This Matters:**
- Captures both WHAT the word is (token) and WHERE it is (position)
- Creates a rich starting representation for the Transformer blocks

### 2. Transformer Blocks (Steps 2-4)

Each Transformer block processes the embeddings through two main components:
- **Multi-Head Self-Attention** - Lets tokens share information
- **MLP (Feed-Forward Network)** - Refines each token independently

GPT-2 small has 12 such blocks stacked sequentially.

---

### 2A. Multi-Head Self-Attention

#### **Core Idea:**
Allow each token to "look at" all previous tokens and gather relevant context.

#### **The Query-Key-Value Mechanism:**

**Step 1: Create Q, K, V vectors**

For each token embedding, create three new vectors:
- **Query (Q):** "What am I looking for?"
- **Key (K):** "What do I contain?"
- **Value (V):** "What information do I provide?"

These are created by multiplying the embedding with learned weight matrices:
```
Q = Embedding × W_q  (768 → 64 for each head)
K = Embedding × W_k  (768 → 64)
V = Embedding × W_v  (768 → 64)
```

**Step 2: Compute Attention Scores**

For each token, compare its Query with all Keys:
```
Score = (Q · K^T) / √(head_dimension)

Example for "sat":
- How much should "sat" attend to "The"? → Q_sat · K_The
- How much should "sat" attend to "cat"? → Q_sat · K_cat
- How much should "sat" attend to "sat"? → Q_sat · K_sat
```

The division by √64 prevents scores from getting too large.

**Step 3: Apply Causal Mask**

Prevent looking at future tokens:
```
Mask future positions with -∞:

      The  cat  sat  on
The   0   -∞   -∞   -∞
cat   0    0   -∞   -∞
sat   0    0    0   -∞
on    0    0    0    0
```

This ensures the model can only use past context (causal/autoregressive).

**Step 4: Softmax to Probabilities**

Convert scores to probabilities (sum to 1):
```
Attention_weights = softmax(scores)

Example for "sat":
[0.15, 0.35, 0.50, 0.00]  ← attending mostly to itself and "cat"
```

**Step 5: Weighted Sum of Values**

Multiply attention weights with Value vectors:
```
Output = Attention_weights × V

This creates a context-aware representation that combines
information from all relevant previous tokens.
```

#### **Multi-Head Attention:**

**Why Multiple Heads?**

Different heads learn different patterns:
- **Head 1:** Might focus on syntactic relationships (subject-verb)
- **Head 2:** Might track long-range dependencies
- **Head 3:** Might capture semantic similarity
- **Head 4:** Might detect copying patterns

**How It Works:**

1. Split Q, K, V into 12 heads (64 dimensions each)
2. Each head runs attention independently
3. Concatenate all head outputs (12 × 64 = 768)
4. Apply final linear projection

```
Input: [seq_len, 768]
  ↓
Split into 12 heads: 12 × [seq_len, 64]
  ↓
Attention for each head independently
  ↓
Concatenate: [seq_len, 768]
  ↓
Linear projection: [seq_len, 768]
  ↓
Output: [seq_len, 768]
```

---

### 2B. MLP (Feed-Forward Network)

#### **Purpose:**
Refine each token's representation independently (no interaction between tokens).

#### **Architecture:**

```
Input: [seq_len, 768]
  ↓
Linear 1: [seq_len, 768] → [seq_len, 3072]  (expand 4x)
  ↓
GELU Activation
  ↓
Linear 2: [seq_len, 3072] → [seq_len, 768]  (compress back)
  ↓
Output: [seq_len, 768]
```

#### **GELU Activation:**

GELU (Gaussian Error Linear Unit) is smoother than ReLU:
```
GELU(x) = x * Φ(x)

Where Φ is the cumulative distribution function.

Approximation:
GELU(x) ≈ 0.5 * x * (1 + tanh(√(2/π) * (x + 0.044715 * x³)))
```

**Properties:**
- Small negative values: partially pass through (unlike ReLU which zeros them)
- Large positive values: pass through fully
- Smooth, differentiable everywhere
- Helps capture subtle patterns

#### **Why MLP Matters:**

After attention mixes information between tokens, MLP processes each token's representation independently to:
- Add non-linearity and expressiveness
- Refine and distill the gathered context
- Store factual knowledge (in the weights)

---

### 2C. Residual Connections & Layer Norm

#### **Residual Connections:**

Add the input directly to the output:
```
output = input + transformation(input)
```

**Used twice per block:**
1. After self-attention: `x = x + attention(norm(x))`
2. After MLP: `x = x + mlp(norm(x))`

**Benefits:**
- Prevents information loss through deep networks
- Creates "gradient highways" for better learning
- Allows each block to make small refinements
- Enables training of very deep models (GPT-2: 12 blocks)

#### **Layer Normalization:**

Normalizes across the embedding dimension:
```
normalized = (x - mean(x)) / √(variance(x) + ε)
output = γ * normalized + β
```

Where γ and β are learned parameters.

**Applied 3 times:**
1. Before self-attention
2. Before MLP
3. Before final output projection

**Benefits:**
- Stabilizes training and inference
- Makes model less sensitive to initialization
- Helps with gradient flow

---

### 2D. Complete Transformer Block Flow

```
Input: [seq_len, 768]
  ↓
┌─────────────────────────────────────┐
│ 1. Layer Norm                       │
│ 2. Multi-Head Self-Attention        │
│ 3. Residual: x = x + attn_output    │
│ 4. Layer Norm                       │
│ 5. MLP                              │
│ 6. Residual: x = x + mlp_output     │
└─────────────────────────────────────┘
  ↓
Output: [seq_len, 768]
  ↓
(Feed to next block)
```

This structure repeats 12 times in GPT-2 small.

---

### 3. Final Output & Token Generation (Step 5)

After all Transformer blocks, convert the final hidden states to token probabilities.

#### **Language Modeling Head:**

```
Final hidden state (last token): [768]
  ↓
Linear projection: [768] → [50,257]
  ↓
Logits: [50,257]  (one score per vocabulary token)
```

These are raw scores (logits) - can be any value.

#### **From Logits to Probabilities:**

**Step 1: Apply Temperature**

Control randomness:
```
logits = logits / temperature

- temperature = 0.5 → More focused, predictable
- temperature = 1.0 → Balanced
- temperature = 2.0 → More random, creative
```

**Step 2: Apply Top-k Filtering**

Keep only the k most likely tokens:
```
If top_k = 50:
  Keep top 50 tokens
  Set others to -∞
```

**Step 3: Softmax**

Convert to probabilities:
```
probabilities = exp(logits) / sum(exp(logits))

Now each probability is between 0 and 1
And they sum to 1.0
```

**Step 4: Apply Top-p (Nucleus) Filtering**

Keep smallest set with cumulative probability ≥ p:
```
If top_p = 0.9:
  Sort tokens by probability
  Keep tokens until cumulative sum ≥ 0.9
  Renormalize
```

**Step 5: Sample**

Randomly select from remaining tokens based on their probabilities:
```
If probabilities = [0.4, 0.35, 0.15, 0.1]:
  40% chance of token 0
  35% chance of token 1
  15% chance of token 2
  10% chance of token 3
```

---

## 🔄 How Multiple Blocks Interact

### Information Flow:

```
Input Text: "The cat sat on the"
  ↓
Embeddings: [5, 768]
  ↓
Block 1:
  - Attention: Simple patterns (nearby words)
  - MLP: Basic refinements
  ↓
Block 2:
  - Attention: More complex relationships
  - MLP: Deeper refinements
  ↓
...
  ↓
Block 12:
  - Attention: Long-range dependencies
  - MLP: High-level concepts
  ↓
Final representation: [5, 768]
  ↓
Last token's representation → Next token prediction
```

### Progressive Refinement:

- **Early blocks:** Focus on local, syntactic patterns
- **Middle blocks:** Capture semantic relationships
- **Late blocks:** Encode high-level context and meaning

Each block builds on the previous one, gradually enriching the representation.

---

## 🎨 Visualization Features

### 1. Embedding Heatmaps
- Shows token and positional embeddings
- Visualizes combined input representation
- Highlights how position information is encoded

### 2. Attention Patterns
- Interactive heatmaps for each head
- Shows which tokens attend to which
- Reveals learned patterns (syntax, semantics, etc.)

### 3. Multi-Head Overview
- Side-by-side comparison of all heads
- Demonstrates diversity of learned patterns
- Shows parallel processing

### 4. MLP Transformations
- Before/after visualization
- Shows how MLP refines representations
- Highlights changes made to embeddings

### 5. Residual Flow
- Tracks embedding evolution across blocks
- Shows progressive refinement
- Demonstrates information preservation

### 6. Probability Distribution
- Bar chart of most likely next tokens
- Real-time sampling demonstration
- Interactive parameter adjustment

---

## ⚙️ Configuration Options

### Model Settings

**Number of Blocks (1-12):**
- More blocks = deeper network = richer representations
- GPT-2 small uses 12 blocks

**Number of Heads (1-12):**
- More heads = more parallel attention patterns
- GPT-2 small uses 12 heads

### Generation Settings

**Temperature (0.1-2.0):**
- Low (0.2): Deterministic, safe, repetitive
- Medium (0.8): Balanced
- High (1.5): Creative, diverse, unpredictable

**Top-k (0-100):**
- Limits sampling to k most likely tokens
- Higher = more diversity
- 0 = disabled

**Top-p (0.0-1.0):**
- Nucleus sampling threshold
- 0.9 = sample from smallest set with 90% probability mass
- Lower = more focused, Higher = more diverse

---

## 🧠 Key Concepts Explained

### Self-Attention
**Question:** How do we incorporate context from previous words?

**Answer:** Self-attention lets each token "look at" all previous tokens and decide how much to focus on each one. The attention mechanism computes similarity scores and uses them to create weighted combinations of information.

### Causal Masking
**Question:** Why can't the model see future tokens?

**Answer:** For text generation, we need the model to predict the next word based only on previous words. Causal masking (setting future positions to -∞ before softmax) enforces this constraint.

### Residual Connections
**Question:** Why add the input to the output?

**Answer:** Deep networks can suffer from vanishing gradients and information loss. Residual connections create shortcuts that:
1. Preserve information from early layers
2. Enable gradient flow during training
3. Allow each layer to learn refinements rather than complete transformations

### Layer Normalization
**Question:** Why normalize?

**Answer:** Normalization stabilizes the learning process by:
1. Preventing activations from growing too large or small
2. Making the model less sensitive to initialization
3. Improving gradient flow and convergence

### Multi-Head Attention
**Question:** Why use multiple attention heads?

**Answer:** Different heads can specialize in different patterns:
- Syntactic dependencies (subject-verb agreement)
- Semantic relationships (synonyms, analogies)
- Positional patterns (nearby words vs. distant words)
- Copying mechanisms (repeating entities)

This diversity makes the model more expressive and capable.

### GELU Activation
**Question:** Why GELU instead of ReLU?

**Answer:** GELU is smoother and more expressive:
- Allows small negative values to pass (unlike ReLU)
- Smooth gradient everywhere (better for optimization)
- Empirically performs better in Transformers
- Captures both subtle and strong patterns

---

## 📊 Understanding the Visualizations

### Embedding Heatmaps
**What to look for:**
- Patterns in token embeddings (similar words have similar patterns)
- Positional structure (position embeddings often show wavelike patterns)
- Combined effects (how position and content interact)

### Attention Patterns
**What to look for:**
- Diagonal patterns: Tokens attending to nearby words
- Vertical lines: Tokens that many positions attend to (important words)
- Horizontal bands: Positions that attend broadly
- Sparse patterns: Focused attention on specific words

### Probability Distributions
**What to look for:**
- Concentration of probability mass (peaked = confident)
- Multiple high-probability options (uncertainty or multiple valid continuations)
- Long tail (many low-probability options)
- Effect of temperature on distribution shape

---

## 🎓 Educational Use Cases

### For Beginners
1. Start with simple inputs like "The cat"
2. Use 2-4 blocks and 4 heads
3. Focus on embeddings and attention patterns
4. Experiment with temperature

### For Intermediate Users
1. Try longer sequences
2. Use full 12 blocks and 12 heads
3. Compare attention patterns across blocks
4. Analyze residual connections

### For Advanced Users
1. Implement modifications (different activations, attention variants)
2. Compare with real GPT-2 weights
3. Analyze specific linguistic phenomena
4. Study attention head specialization

---

## 🔧 Technical Details

### Architecture Specifications

```
GPT-2 Small Configuration:
- Vocabulary Size: 50,257 tokens
- Embedding Dimension: 768
- Number of Layers: 12
- Number of Heads: 12
- Head Dimension: 64 (768 / 12)
- MLP Hidden Dimension: 3,072 (4 × 768)
- Maximum Sequence Length: 1,024
- Total Parameters: ~117 million
```

### Computational Complexity

**Self-Attention:** O(n² × d)
- n = sequence length
- d = embedding dimension
- Quadratic in sequence length (main bottleneck)

**MLP:** O(n × d²)
- Linear in sequence length
- Quadratic in embedding dimension

**Total per block:** O(n² × d + n × d²)

For typical settings (n < 1000, d = 768), attention dominates.

### Memory Requirements

**Activations per token:** ~3 KB
- Input embedding: 768 × 4 bytes
- Per block: 768 × 4 bytes
- Attention weights: n × n × 4 bytes (varies with sequence length)

**Model parameters:** ~468 MB (for GPT-2 small)

---

## 🚦 Common Questions

**Q: Why does the model sometimes generate nonsensical text?**
A: This simplified model uses random weights. Real GPT-2 is trained on billions of tokens to learn meaningful patterns.

**Q: What's the difference between greedy and sampling?**
A: Greedy always picks the highest-probability token (deterministic). Sampling randomly selects based on probabilities (stochastic, more diverse).

**Q: Why are there 12 heads specifically?**
A: This was chosen empirically by OpenAI researchers. Different models use different numbers (8, 16, 32, etc.).

**Q: Can I load pre-trained GPT-2 weights?**
A: This implementation is educational. For production use, use Hugging Face Transformers library.

**Q: What's the difference between GPT-2 and GPT-3?**
A: Main differences are scale:
- GPT-2: 117M - 1.5B parameters
- GPT-3: 175B parameters
- Architecture is very similar

---

## 🎯 Learning Objectives

After using this tool, you should understand:

✅ How text is converted to numerical representations
✅ What self-attention computes and why it's useful
✅ Why multi-head attention is powerful
✅ How residual connections enable deep networks
✅ The role of layer normalization
✅ How MLPs refine token representations
✅ The complete forward pass from input to output
✅ Different sampling strategies and their effects
✅ How temperature controls randomness
✅ Why Transformers are powerful for language

---

## 📝 Code Structure

```
transformer_explainer.py
├── Configuration (TransformerConfig)
├── Tokenizer (SimpleTokenizer)
├── Model Components
│   ├── AttentionHead
│   ├── MultiHeadAttention
│   ├── MLP
│   ├── LayerNorm
│   ├── TransformerBlock
│   └── GPT2Model
├── Visualization Functions
│   ├── visualize_embeddings()
│   ├── visualize_attention()
│   ├── visualize_all_heads()
│   ├── visualize_mlp_activation()
│   ├── visualize_residual_connections()
│   └── visualize_probabilities()
└── Main Application (main())
```

---

## 🔗 Additional Resources

### Papers
- "Attention Is All You Need" (Vaswani et al., 2017)
- "Language Models are Unsupervised Multitask Learners" (Radford et al., 2019)

### Tutorials
- The Illustrated Transformer (Jay Alammar)
- The Annotated Transformer (Harvard NLP)
- GPT in 60 Lines of NumPy (Jay Mody)

### Libraries
- Hugging Face Transformers
- PyTorch
- TensorFlow

---

## 📄 License

This educational tool is provided as-is for learning purposes.

---

## 🙏 Acknowledgments

Based on the GPT-2 architecture by OpenAI and inspired by various educational resources in the NLP community.

---

**Happy Learning! 🚀**

Explore, experiment, and understand how modern AI language models work from the inside out!
