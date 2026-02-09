"""
Standalone Transformer Demo
===========================
Run this script to see a text generation example without needing Streamlit.
This demonstrates the core functionality in a simple, readable format.

Usage: python standalone_demo.py
"""

import numpy as np
from typing import List, Tuple

# Set random seed for reproducibility
np.random.seed(42)


class SimpleTokenizer:
    """Simple character-level tokenizer"""
    
    def __init__(self):
        self.vocab = {'<PAD>': 0, '<UNK>': 1, '<BOS>': 2, '<EOS>': 3}
        chars = " abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.,!?;:-'\""
        for i, char in enumerate(chars, start=4):
            self.vocab[char] = i
        
        self.id_to_token = {v: k for k, v in self.vocab.items()}
        self.vocab_size = len(self.vocab)
    
    def encode(self, text: str) -> List[int]:
        return [self.vocab.get(char, self.vocab['<UNK>']) for char in text]
    
    def decode(self, token_ids: List[int]) -> str:
        return ''.join([self.id_to_token.get(tid, '<UNK>') for tid in token_ids])


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Numerically stable softmax"""
    x_max = np.max(x, axis=axis, keepdims=True)
    exp_x = np.exp(x - x_max)
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)


def gelu(x: np.ndarray) -> np.ndarray:
    """GELU activation function"""
    return 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x**3)))


def attention_head(x: np.ndarray, W_q: np.ndarray, W_k: np.ndarray, W_v: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Single attention head"""
    seq_len = x.shape[0]
    head_dim = W_q.shape[1]
    
    # Project to Q, K, V
    Q = x @ W_q
    K = x @ W_k
    V = x @ W_v
    
    # Compute attention scores
    scores = (Q @ K.T) / np.sqrt(head_dim)
    
    # Apply causal mask
    mask = np.triu(np.ones((seq_len, seq_len)) * -1e9, k=1)
    scores = scores + mask
    
    # Softmax
    attention_weights = softmax(scores, axis=-1)
    
    # Weighted sum
    output = attention_weights @ V
    
    return output, attention_weights


def multi_head_attention(x: np.ndarray, n_heads: int = 4, n_embd: int = 768) -> Tuple[np.ndarray, List[np.ndarray]]:
    """Multi-head self-attention"""
    head_dim = n_embd // n_heads
    
    # Initialize random weights for each head
    head_outputs = []
    all_attention_weights = []
    
    for _ in range(n_heads):
        W_q = np.random.randn(n_embd, head_dim) * 0.02
        W_k = np.random.randn(n_embd, head_dim) * 0.02
        W_v = np.random.randn(n_embd, head_dim) * 0.02
        
        output, attention = attention_head(x, W_q, W_k, W_v)
        head_outputs.append(output)
        all_attention_weights.append(attention)
    
    # Concatenate and project
    concat_output = np.concatenate(head_outputs, axis=-1)
    W_o = np.random.randn(n_embd, n_embd) * 0.02
    output = concat_output @ W_o
    
    return output, all_attention_weights


def mlp(x: np.ndarray, n_embd: int = 768) -> np.ndarray:
    """Feed-forward network"""
    hidden_dim = 4 * n_embd
    
    # First linear layer
    W1 = np.random.randn(n_embd, hidden_dim) * 0.02
    b1 = np.zeros(hidden_dim)
    hidden = x @ W1 + b1
    
    # GELU activation
    hidden = gelu(hidden)
    
    # Second linear layer
    W2 = np.random.randn(hidden_dim, n_embd) * 0.02
    b2 = np.zeros(n_embd)
    output = hidden @ W2 + b2
    
    return output


def layer_norm(x: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    """Layer normalization"""
    mean = np.mean(x, axis=-1, keepdims=True)
    var = np.var(x, axis=-1, keepdims=True)
    normalized = (x - mean) / np.sqrt(var + eps)
    
    # Learned parameters (simplified: gamma=1, beta=0)
    return normalized


def transformer_block(x: np.ndarray, n_heads: int = 4, n_embd: int = 768) -> Tuple[np.ndarray, List[np.ndarray]]:
    """Single Transformer block"""
    
    # Self-attention with residual
    normed_x = layer_norm(x)
    attn_output, attention_weights = multi_head_attention(normed_x, n_heads, n_embd)
    x = x + attn_output  # Residual connection
    
    # MLP with residual
    normed_x = layer_norm(x)
    mlp_output = mlp(normed_x, n_embd)
    x = x + mlp_output  # Residual connection
    
    return x, attention_weights


def full_transformer(text: str, n_blocks: int = 4, n_heads: int = 4, n_embd: int = 128):
    """Complete Transformer forward pass demonstration"""
    
    print("=" * 80)
    print("TRANSFORMER FORWARD PASS DEMONSTRATION")
    print("=" * 80)
    print()
    
    # Initialize tokenizer
    tokenizer = SimpleTokenizer()
    vocab_size = tokenizer.vocab_size
    
    # Encode text
    token_ids = tokenizer.encode(text)
    tokens = [tokenizer.id_to_token[tid] for tid in token_ids]
    
    print(f"📝 Input Text: '{text}'")
    print(f"🔢 Tokens: {tokens}")
    print(f"🆔 Token IDs: {token_ids}")
    print(f"📊 Sequence Length: {len(token_ids)}")
    print()
    
    # Step 1: Embeddings
    print("-" * 80)
    print("STEP 1: EMBEDDINGS")
    print("-" * 80)
    
    token_embedding = np.random.randn(vocab_size, n_embd) * 0.02
    position_embedding = np.random.randn(1024, n_embd) * 0.02
    
    token_embeds = token_embedding[token_ids]
    position_ids = np.arange(len(token_ids))
    position_embeds = position_embedding[position_ids]
    
    x = token_embeds + position_embeds
    
    print(f"✓ Token embeddings shape: {token_embeds.shape}")
    print(f"✓ Position embeddings shape: {position_embeds.shape}")
    print(f"✓ Combined embeddings shape: {x.shape}")
    print(f"✓ Embedding dimension: {n_embd}")
    print()
    
    # Steps 2-4: Transformer Blocks
    print("-" * 80)
    print(f"STEPS 2-4: TRANSFORMER BLOCKS (n={n_blocks})")
    print("-" * 80)
    
    all_block_outputs = []
    all_attention_weights = []
    
    for i in range(n_blocks):
        print(f"\n▶ Block {i + 1}/{n_blocks}")
        
        x, attention_weights = transformer_block(x, n_heads, n_embd)
        all_block_outputs.append(x.copy())
        all_attention_weights.append(attention_weights)
        
        print(f"  ✓ Multi-head attention with {n_heads} heads")
        print(f"  ✓ MLP transformation (expansion 4x)")
        print(f"  ✓ Residual connections applied")
        print(f"  ✓ Output shape: {x.shape}")
        
        # Show attention pattern for last token
        last_token_attention = attention_weights[0][-1]  # First head, last token
        print(f"  📊 Last token attention (head 1): {last_token_attention}")
    
    print()
    
    # Step 5: Output & Prediction
    print("-" * 80)
    print("STEP 5: OUTPUT & NEXT TOKEN PREDICTION")
    print("-" * 80)
    
    # Final layer norm
    x = layer_norm(x)
    
    # Language modeling head
    lm_head = np.random.randn(n_embd, vocab_size) * 0.02
    logits = x @ lm_head
    
    # Get logits for last token
    last_logits = logits[-1]
    
    print(f"✓ Final hidden state shape: {x.shape}")
    print(f"✓ Logits shape: {logits.shape}")
    print()
    
    # Apply temperature and get probabilities
    temperature = 0.8
    last_logits = last_logits / temperature
    probabilities = softmax(last_logits)
    
    # Get top 10 predictions
    top_k = 10
    top_indices = np.argsort(probabilities)[-top_k:][::-1]
    
    print(f"🎯 TOP {top_k} PREDICTED NEXT TOKENS (temperature={temperature}):")
    print()
    for rank, idx in enumerate(top_indices, 1):
        token = tokenizer.id_to_token.get(idx, '<UNK>')
        prob = probabilities[idx]
        bar_length = int(prob * 50)
        bar = '█' * bar_length
        print(f"  {rank:2d}. '{token:4s}' {bar} {prob:6.2%}")
    
    # Sample next token
    next_token_id = np.random.choice(len(probabilities), p=probabilities)
    next_token = tokenizer.id_to_token[next_token_id]
    
    print()
    print(f"🎲 Sampled next token: '{next_token}' (ID: {next_token_id}, prob: {probabilities[next_token_id]:.2%})")
    print(f"📖 Complete sequence: '{text}{next_token}'")
    print()
    
    # Summary statistics
    print("-" * 80)
    print("SUMMARY")
    print("-" * 80)
    print(f"Model Configuration:")
    print(f"  • Embedding dimension: {n_embd}")
    print(f"  • Number of blocks: {n_blocks}")
    print(f"  • Number of heads: {n_heads}")
    print(f"  • Vocabulary size: {vocab_size}")
    print(f"  • Sequence length: {len(token_ids)}")
    print()
    print(f"Computation:")
    print(f"  • Total parameters (approx): {estimate_parameters(n_embd, n_blocks, n_heads, vocab_size):,}")
    print(f"  • Attention operations: {n_blocks * n_heads}")
    print(f"  • MLP operations: {n_blocks}")
    print()
    print("=" * 80)
    
    return x, all_attention_weights, probabilities


def estimate_parameters(n_embd: int, n_blocks: int, n_heads: int, vocab_size: int) -> int:
    """Estimate total number of parameters"""
    
    # Embeddings
    token_emb = vocab_size * n_embd
    pos_emb = 1024 * n_embd
    
    # Per block
    # Attention: Q, K, V projections + output projection
    attn_params = 3 * (n_embd * (n_embd // n_heads) * n_heads) + n_embd * n_embd
    
    # MLP: two linear layers
    mlp_params = n_embd * (4 * n_embd) + (4 * n_embd) * n_embd
    
    # Layer norms (2 per block, simplified)
    ln_params = 2 * n_embd * 2
    
    block_params = (attn_params + mlp_params + ln_params) * n_blocks
    
    # Output head
    lm_head = n_embd * vocab_size
    
    return token_emb + pos_emb + block_params + lm_head


def demonstrate_attention_pattern():
    """Demonstrate a simple attention pattern"""
    
    print("\n" + "=" * 80)
    print("ATTENTION PATTERN VISUALIZATION")
    print("=" * 80)
    print()
    
    # Simple example
    text = "cat sat"
    tokenizer = SimpleTokenizer()
    token_ids = tokenizer.encode(text)
    tokens = [tokenizer.id_to_token[tid] for tid in token_ids]
    
    # Create simple embeddings
    n_embd = 64
    x = np.random.randn(len(token_ids), n_embd) * 0.1
    
    # Single attention head
    head_dim = 64
    W_q = np.random.randn(n_embd, head_dim) * 0.02
    W_k = np.random.randn(n_embd, head_dim) * 0.02
    W_v = np.random.randn(n_embd, head_dim) * 0.02
    
    output, attention_weights = attention_head(x, W_q, W_k, W_v)
    
    print(f"Input: '{text}'")
    print(f"Tokens: {tokens}")
    print()
    print("Attention Matrix (rows attend TO columns):")
    print()
    
    # Print header
    print("      ", end="")
    for token in tokens:
        print(f"  {token:^6s}", end="")
    print()
    
    # Print attention weights
    for i, token_from in enumerate(tokens):
        print(f"{token_from:^6s}", end="")
        for j in range(len(tokens)):
            weight = attention_weights[i, j]
            if weight > 0.1:
                symbol = "█" * min(int(weight * 10), 6)
            else:
                symbol = "·"
            print(f"  {symbol:^6s}", end="")
        print(f"  ({attention_weights[i, :].sum():.2f})")
    
    print()
    print("Legend: █ = strong attention, · = weak attention")
    print("Note: Each row sums to 1.0 (probabilities)")
    print("Note: Upper triangle is masked (can't attend to future)")
    print()


if __name__ == "__main__":
    # Run main demonstration
    print("\n")
    full_transformer(
        text="The cat sat on the",
        n_blocks=4,
        n_heads=4,
        n_embd=128
    )
    
    # Run attention visualization
    demonstrate_attention_pattern()
    
    print("\n" + "=" * 80)
    print("NOTES:")
    print("=" * 80)
    print("""
This demonstration uses RANDOM WEIGHTS, so the predictions are meaningless.
In a real trained model like GPT-2:
  • Weights are learned from billions of tokens
  • Attention patterns capture linguistic structure
  • Predictions are coherent and contextual

Key Takeaways:
  1. Text → Numbers (embeddings with position)
  2. Transformer blocks mix and refine information
  3. Self-attention lets tokens share context
  4. MLPs process each token independently
  5. Residual connections preserve information
  6. Final layer produces probabilities over vocabulary

For interactive visualization, run: streamlit run transformer_explainer.py
    """)
    print("=" * 80)
